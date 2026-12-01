#!/usr/bin/env python3
"""Tests for the offline target library and target validation (xulab_library).

Offline by construction: no RCSB call is made and none is possible, because the
library has no network route at all. The structure parsing is tested against the
repository's own committed example target and against synthetic fixtures from
`test_target_tools`, so the same files exercise both layers.

The assertions concentrate on the claims a target record must not make: that a
prepared file is the original, that an unmodelled residue is a usable hotspot,
that a selection has been tested, that a chain can be guessed, or that a
structure's limitations are not worth mentioning.

    python lab/scripts/test_target_library.py

Exit 0 all assertions passed, 1 at least one failed.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "lab" / "notebooks"))
sys.path.insert(0, str(REPOSITORY / "lab" / "scripts"))
os.environ["XULAB_BC2_HOME"] = str(REPOSITORY)
os.environ["XULAB_DEPLOYMENT"] = "test"

SCRATCH = Path(tempfile.mkdtemp(prefix="xulab_library_test_"))
os.environ["XULAB_PROJECT_ROOT"] = str(SCRATCH / "project")
os.environ["XULAB_TARGETS"] = str(SCRATCH / "targets")
os.environ["XULAB_MEMORY"] = str(SCRATCH / "memory.sqlite3")

import xulab_hpc as hpc                                               # noqa: E402
import xulab_store as store_module                                    # noqa: E402
import xulab_library as library                                       # noqa: E402
import test_target_tools as target_tests                              # noqa: E402

importlib.reload(hpc)
importlib.reload(store_module)
importlib.reload(library)

CHECKS = {"passed": 0, "failed": 0}
EXAMPLE_TARGET = REPOSITORY / "lab" / "targets" / "CD19_ECD.pdb"


def check(condition, description: str) -> None:
    if condition:
        CHECKS["passed"] += 1
    else:
        CHECKS["failed"] += 1
        print(f"FAIL  {description}")


def equal(produced, expected, description: str) -> None:
    check(produced == expected, f"{description}: got {produced!r}, expected {expected!r}")


def store() -> store_module.Store:
    return store_module.store()


# --------------------------------------------------------------------------- #
# residue lists
# --------------------------------------------------------------------------- #

def test_residue_lists_are_parsed_not_guessed() -> None:
    parsed = library.parse_residue_list("A162, A219-222 ,A225", "A")
    equal([number for _letter, number in parsed["residues"]],
          [162, 219, 220, 221, 222, 225], "a mixed list and range expand in order")
    equal(parsed["text"], "A162,A219,A220,A221,A222,A225", "and normalise to one spelling")
    equal(parsed["problems"], [], "a well formed list has no problems")

    unqualified = library.parse_residue_list("162,164", "B")
    equal(parsed_chains(unqualified), {"B"}, "a bare number takes the chain it was given")

    duplicates = library.parse_residue_list("A5,A5,A5-7", "A")
    equal([number for _letter, number in duplicates["residues"]], [5, 6, 7],
          "a residue named twice appears once")

    broken = library.parse_residue_list("A162, nonsense, 300-299, A1-900", "A")
    equal([number for _letter, number in broken["residues"]], [162, 299, 300],
          "a reversed range is read in order and a nonsense token is dropped")
    check(any("nonsense" in problem for problem in broken["problems"]),
          "an unparseable token is reported rather than silently dropped")
    check(any("too wide" in problem for problem in broken["problems"]),
          "an absurdly wide range is refused and reported")

    crossed = library.parse_residue_list("A10-B20", "A")
    check(any("two chains" in problem for problem in crossed["problems"]),
          "a range spanning two chains is refused")

    equal(library.parse_residue_list("", "A")["residues"], [],
          "an empty hotspot list is empty, which is allowed")


def parsed_chains(parsed: dict) -> set:
    return {letter for letter, _number in parsed["residues"]}


def test_the_residue_picker_only_offers_residues_that_exist() -> None:
    choices = library.residue_choices(EXAMPLE_TARGET, "A")
    equal(len(choices), 227, "every residue present in the example target is offered")
    numbers = {number for _label, (_chain, number) in choices}
    equal(min(numbers), 21, "the list starts at the first residue present")
    equal(max(numbers), 277, "and ends at the last")
    for gap in (40, 45, 140, 180):
        check(gap not in numbers,
              f"residue {gap}, which the depositors did not model, cannot be picked")
    labels = dict(choices)
    check("A162 Y" in labels or any(label.startswith("A162 ") for label in labels),
          "each label carries the residue's own one-letter code")
    equal(library.residue_choices(EXAMPLE_TARGET, "Z"), [],
          "a chain that is not in the file offers nothing")


# --------------------------------------------------------------------------- #
# Feature 2: validation
# --------------------------------------------------------------------------- #

def test_validation_reports_what_the_file_holds() -> None:
    report = library.validation_report(EXAMPLE_TARGET, "A")
    equal(report["format"], "pdb", "the format is read")
    equal(report["chain"], "A", "the single polymer chain resolves without asking")
    equal(len(report["sequence"]), 227, "the sequence of what is present is reported")
    check("21-277 as deposited" in report["numbering"],
          f"the numbering is quoted as deposited: {report['numbering']}")
    equal(report["coordinate_gaps"], [(40, 47), (138, 152), (177, 183)],
          "the unmodelled loops are reported")
    check(any("Unmodelled residues" in note for note in report["limitations"]),
          "and named as a structural limitation")
    check(any("NOT ESTABLISHED" in note for note in report["limitations"]),
          "the report refuses to claim the site is reachable on a cell")
    equal(report["problems"], [], "a clean file has no problems")

    lines = "\n".join(library.report_lines(report))
    for expected in ("chains present in the coordinates", "selected chain : A",
                     "numbering    :", "sequence     :", "structural limitations"):
        check(expected in lines, f"the printed report carries {expected!r}")


def test_validation_refuses_a_hotspot_that_is_not_there() -> None:
    report = library.validation_report(EXAMPLE_TARGET, "A", hotspots="A162,A45,A9999")
    check(any("not present in this file's coordinates" in problem
              for problem in report["problems"]),
          "a hotspot outside the coordinates is reported as a problem")
    problem = " ".join(report["problems"])
    check("A45" in problem, "a hotspot inside an unmodelled gap is named")
    check("A9999" in problem, "a hotspot outside the modelled range is named")
    check("A162" not in problem.replace("A1629", ""), "a valid hotspot is not reported")
    check(report["geometry"], "the geometry of the valid hotspots is still measured")
    check(any("NOT ESTABLISHED" in note for note in report["geometry"]),
          "and the geometry refuses to claim accessibility")


def test_validation_reports_several_chains_without_choosing() -> None:
    two_chain = SCRATCH / "two_chain.pdb"
    target_tests.pdb_fixture(two_chain)
    report = library.validation_report(two_chain)
    equal(report["chain"], "", "a file with several polymer chains resolves to no chain")
    check("has to be named" in report["chain_note"],
          f"and says the chain has to be named: {report['chain_note']}")
    check("longest chain is not assumed" in report["chain_note"],
          "explaining why it is not guessed")
    polymers = [entry for entry in report["chains"] if entry.get("polymer")]
    check(len(polymers) >= 2, "both chains are listed")
    check(any("polymer chains" in note and "partner chain" in note
              for note in report["limitations"]),
          "and the partner chain is named as a limitation of the prepared target")
    check(any("Non-protein atoms" in note for note in report["limitations"]),
          "the ligand and water in the fixture are named")
    check(any("engineered difference" in note for note in report["limitations"]),
          "the declared mutations and tags are named")


def test_a_sequence_target_says_what_it_cannot_report() -> None:
    fasta = SCRATCH / "seq.fasta"
    fasta.write_text(">x\nACDEFGHIKLMNPQRSTVWY\n", encoding="utf-8")
    report = library.validation_report(fasta)
    equal(report["format"], "fasta", "a FASTA file is recognised")
    equal(report["sequence"], "ACDEFGHIKLMNPQRSTVWY", "its sequence is read")
    check(any("predicts the target's own fold" in note for note in report["limitations"]),
          "it says the campaign predicts the structure")
    check(any("no chain, coverage" in note.lower() for note in report["limitations"]),
          "and that no coverage report is possible from a sequence")
    equal(report["coordinate_gaps"], [], "with no coordinates there are no gaps to report")


def test_an_unreadable_file_is_an_outcome() -> None:
    report = library.validation_report(SCRATCH / "not_there.pdb")
    check(report["problems"], "a missing file is reported")
    equal(report["chains"], [], "and nothing is invented about it")
    junk = SCRATCH / "junk.pdb"
    junk.write_text("this is not a structure\n", encoding="utf-8")
    second = library.validation_report(junk)
    check(second["problems"], "an unparseable file is reported too")


# --------------------------------------------------------------------------- #
# Feature 1: discovery
# --------------------------------------------------------------------------- #

def test_discovery_finds_files_in_the_configured_directories() -> None:
    directory = SCRATCH / "my_library"
    (directory / "nested").mkdir(parents=True, exist_ok=True)
    (directory / "one.pdb").write_text(EXAMPLE_TARGET.read_text(encoding="utf-8"),
                                       encoding="utf-8")
    (directory / "nested" / "two.cif").write_text("data_x\n_atom_site.group_PDB\n",
                                                  encoding="utf-8")
    (directory / "three.fasta").write_text(">x\nACDE\n", encoding="utf-8")
    (directory / "notes.md").write_text("ignore me\n", encoding="utf-8")
    (directory / "results").mkdir(exist_ok=True)
    (directory / "results" / "buried.pdb").write_text("ATOM\n", encoding="utf-8")

    original = os.environ.get("XULAB_TARGET_LIBRARY", "")
    try:
        os.environ["XULAB_TARGET_LIBRARY"] = str(directory)
        found = library.discover_files(refresh=True)
        names = {item["name"] for item in found["files"]}
        equal(names, {"one.pdb", "two.cif", "three.fasta"},
              "structures and sequences are found, other files are not")
        check("buried.pdb" not in names,
              "a results directory is not swept for targets")
        formats = {item["name"]: item["format"] for item in found["files"]}
        equal(formats["one.pdb"], "pdb", "each file's format is read")
        equal(formats["three.fasta"], "fasta", "including FASTA")
        equal(found["roots"], [str(directory)], "the directories searched are reported")

        options = library.library_options(search="one", refresh=True)
        equal(len(options["options"]), 1, "the search narrows the dropdown")
        check("[library]" in options["options"][0][0],
              "a raw file is labelled as a library file, not as a prepared target")
        equal(library.library_options(search="zzz", refresh=False)["options"], [],
              "a search that matches nothing offers nothing")
    finally:
        if original:
            os.environ["XULAB_TARGET_LIBRARY"] = original
        else:
            os.environ.pop("XULAB_TARGET_LIBRARY", None)
        library.discover_files(refresh=True)


def test_the_default_library_roots_follow_the_deployment() -> None:
    roots = [str(root) for root in library.library_roots()]
    check(str(hpc.TARGETS_ROOT) in roots,
          "the deployment's own targets root is searched")
    check(str(Path(hpc.SOURCE_TREE) / "lab" / "targets") in roots,
          "the committed example targets are searched")
    check(str(Path(hpc.PRESETS) / "target") in roots,
          "the shipped presets are searched")
    for root in roots:
        check(str(SCRATCH) in root or str(REPOSITORY) in root,
              f"no default library root escapes this deployment: {root}")


# --------------------------------------------------------------------------- #
# Feature 1: saving
# --------------------------------------------------------------------------- #

def test_saving_keeps_the_original_and_the_prepared_file_apart() -> None:
    saved = library.save_prepared_target(EXAMPLE_TARGET, chain="A", name="example_A",
                                         hotspots="A162,A219-222",
                                         source_kind="library file")
    equal(saved["problems"], [], "a clean save reports no problem")
    record = saved["record"]
    equal(Path(record["source_path"]), EXAMPLE_TARGET,
          "the original path is recorded as it was")
    check(Path(record["prepared_path"]) != EXAMPLE_TARGET,
          "the prepared file is a different file")
    equal(Path(record["prepared_path"]).parent, library.prepared_root(),
          "and lives under targets/prepared/")
    check(EXAMPLE_TARGET.is_file(), "the original is still on disk, unmodified")
    equal(store_module.checksum(EXAMPLE_TARGET), record["source_sha256"],
          "the original's checksum is recorded and still matches")
    check(record["source_sha256"] != record["prepared_sha256"],
          "the two files have different checksums, because they are different files")
    equal(record["chain"], "A", "the chain is recorded")
    equal(record["residue_count"], 227, "the residue count is recorded")
    equal(len(record["sequence"]), 227, "the sequence is recorded")
    equal(record["tested"], 0, "and the target is not marked tested")

    metadata = json.loads(record["metadata_json"])
    for key in ("segments", "absent", "numbering", "limitations", "coordinate_gaps"):
        check(key in metadata, f"the structural metadata carries {key!r}")
    check(any("NOT ESTABLISHED" in note for note in metadata["limitations"]),
          "including the limitation the report refuses to wave away")

    entry = saved["entry"]
    equal(entry["target_path"], record["prepared_path"],
          "the campaign entry points at the prepared file")
    equal(entry["chains"], "A", "and carries the chain")
    equal(entry["hotspots"], "A162,A219,A220,A221,A222", "and the hotspots as normalised")
    check("coldspots" not in entry, "an empty coldspot list is not written into the entry")


def test_saving_the_same_selection_twice_updates_one_record() -> None:
    # A copy with an extra header line, so it is genuinely a file the library
    # has not seen: otherwise this would be the same selection as another test's
    # and would test the wrong thing.
    copied = SCRATCH / "duplicate_source.pdb"
    copied.write_text("REMARK 999 a distinct copy for the duplicate test\n"
                      + EXAMPLE_TARGET.read_text(encoding="utf-8"), encoding="utf-8")
    before = len(store().targets())
    first = library.save_prepared_target(copied, chain="A", name="dup_A")
    check(not first["duplicate"], "a file the library has not seen is not a duplicate")
    equal(len(store().targets()), before + 1, "and adds one record")
    second = library.save_prepared_target(copied, chain="A", name="dup_A", hotspots="A162")
    equal(first["record"]["target_id"], second["record"]["target_id"],
          "the same chain of the same file is the same target")
    check(second["duplicate"], "the second save reports the existing record")
    equal(len(store().targets()), before + 1,
          "and the library still holds one record for that selection, not two")
    equal(store().target(first["record"]["target_id"])["hotspots"], "A162",
          "the record was updated")


def test_saving_refuses_an_ambiguous_chain() -> None:
    two_chain = SCRATCH / "ambiguous.pdb"
    target_tests.pdb_fixture(two_chain)
    saved = library.save_prepared_target(two_chain, chain="", name="ambiguous")
    check(saved["problems"], "preparing without naming the chain is refused")
    check(any("has to be named" in problem for problem in saved["problems"]),
          f"and says so: {saved['problems']}")
    equal(saved["record"], {}, "nothing is recorded")
    equal(saved["entry"], {}, "and no campaign entry is produced")

    named = library.save_prepared_target(two_chain, chain="A", name="ambiguous_A")
    equal(named["problems"], [], "naming the chain succeeds")
    equal(named["record"]["chain"], "A", "with the chain that was named")


def test_a_fasta_is_refused_by_the_structure_route() -> None:
    fasta = SCRATCH / "route.fasta"
    fasta.write_text(">x\nACDEFGHIK\n", encoding="utf-8")
    saved = library.save_prepared_target(fasta, chain="A", name="route")
    check(any("use save_sequence_target" in problem for problem in saved["problems"]),
          "a FASTA sent to the structure route is redirected, not pretended at")
    equal(saved["record"], {}, "and nothing is recorded")


def test_a_sequence_target_is_recorded_as_one() -> None:
    saved = library.save_sequence_target("pasted_example", ">p\nACDEFGHIKLMNPQRSTVWY")
    equal(saved["problems"], [], "a clean paste saves")
    record = saved["record"]
    equal(record["chain"], "", "a sequence target carries no chain")
    equal(record["file_format"], "fasta", "and is recorded as a FASTA target")
    equal(record["residue_count"], 20, "with its length")
    equal(record["tested"], 0, "and is not tested")
    equal(saved["entry"], {"name": record["name"], "target_path": record["prepared_path"]},
          "its campaign entry carries a path and no chain")
    check(Path(record["prepared_path"]).is_file(), "the FASTA file was written")

    rubbish = library.save_sequence_target("bad", "not a protein 123 ***")
    check(rubbish["problems"], "a non-protein paste is refused")
    equal(rubbish["record"], {}, "and nothing is recorded")


def test_a_shipped_preset_is_used_in_place() -> None:
    presets = hpc.available_targets()
    if not presets:
        check(True, "no shipped preset in this checkout, so nothing to test")
        return
    saved = library.save_preset_target(presets[0])
    equal(saved["problems"], [], f"the shipped preset {presets[0]} saves")
    record = saved["record"]
    equal(record["source_path"], record["prepared_path"],
          "a shipped preset is used where it is, with no derived copy")
    equal(record["source_kind"], "shipped preset", "and is labelled as one")
    check("used in place" in record["provenance"] or
          json.loads(record["metadata_json"]).get("used_in_place"),
          "the record says it was used in place")
    equal(record["tested"], 0, "a shipped preset is not marked tested either")
    check(Path(record["prepared_path"]).is_file(), "the preset file is still there")


def test_an_upload_is_stored_unchanged() -> None:
    content = EXAMPLE_TARGET.read_bytes()
    stored = library.import_upload("CD19 copy.pdb", content)
    equal(stored["problems"], [], "a structure upload is accepted")
    path = Path(stored["path"])
    equal(path.read_bytes(), content, "the uploaded bytes are stored byte for byte")
    equal(path.name, "CD19_copy.pdb", "the filename is made safe")
    check("uploads" in str(path.parent), f"and lands in the uploads directory: {path.parent}")
    equal(stored["format"], "pdb", "its format is read")
    check(stored["validation"]["chains"], "and it is validated on arrival")

    refused = library.import_upload("payload.sh", b"#!/bin/sh\n")
    check(refused["problems"], "an unexpected extension is refused")
    equal(refused["path"], "", "and nothing is written")


def test_the_library_table_says_whether_a_target_was_used() -> None:
    columns, rows = library.library_table()
    check("used by a campaign" in columns, "the table has a column for it")
    check(rows, "and there are rows to show")
    for row in rows:
        check(row["used by a campaign"].startswith("no - never used")
              or row["used by a campaign"] not in ("", "yes"),
              f"every row states its use plainly: {row['used by a campaign']!r}")
    first = store().targets()[0]
    store().mark_target_tested(first["target_id"], "campaign t job 9")
    _columns, after = library.library_table(first["name"])
    equal(after[0]["used by a campaign"], "campaign t job 9",
          "once used, the row names the campaign and job that used it")


def test_the_summary_never_implies_a_target_is_proven() -> None:
    summary = library.library_summary(refresh=True)
    check("prepared targets in the library" in summary, "the summary counts the library")
    check("NOT evidence that a campaign has ever run" in summary,
          "and says a prepared target is not a tested one")
    check("library directories searched" in summary,
          "and names where it looked")


def test_the_preview_refuses_rather_than_pretends() -> None:
    try:
        library.preview_target(SCRATCH / "not_there.pdb")
        check(False, "a missing file should be refused")
    except RuntimeError as failure:
        check("not a file" in str(failure), "a missing file is refused readably")
    fasta = SCRATCH / "preview.fasta"
    fasta.write_text(">x\nACDE\n", encoding="utf-8")
    try:
        library.preview_target(fasta)
        check(False, "a FASTA target should be refused")
    except RuntimeError as failure:
        check("no coordinates" in str(failure),
              "a sequence target is refused with the reason, not drawn as a guess")
    try:
        library.preview_target(EXAMPLE_TARGET, "A", "A162")
        check(True, "a real structure either renders or says py3Dmol is missing")
    except RuntimeError as failure:
        check("py3Dmol" in str(failure),
              f"and a missing py3Dmol is a readable message: {failure}")


def main() -> int:
    tests = [value for name, value in sorted(globals().items())
             if name.startswith("test_") and callable(value)]
    for test in tests:
        try:
            test()
        except Exception:                                             # noqa: BLE001
            CHECKS["failed"] += 1
            print(f"ERROR in {test.__name__}:")
            traceback.print_exc()
    total = CHECKS["passed"] + CHECKS["failed"]
    print(f"\n{CHECKS['passed']}/{total} assertions passed across {len(tests)} tests")
    if CHECKS["failed"]:
        print(f"RESULT: FAIL ({CHECKS['failed']} assertion(s) failed)")
        return 1
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
