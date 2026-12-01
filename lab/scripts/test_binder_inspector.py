#!/usr/bin/env python3
"""Tests for campaign rediscovery, the Binder Inspector and the review package.

These are the highest-stakes assertions in the platform, because the Inspector
is what a PI reads. So the tests are mostly about what must *not* happen:

  * no candidate sequence is ever synthesised or substituted;
  * a contacted residue is confirmed against the target file before it is
    reported, and reported as unconfirmed when it cannot be;
  * a list of candidates is never padded to the number that was asked for;
  * the campaign's own ranking CSV and `.cif` files are not modified by
    anything the Inspector or the export does;
  * no affinity, K_D or experimental result appears anywhere;
  * a model-generated sequence is never presented as an expression-ready
    construct;
  * sweeping the results root twice does not duplicate a campaign or lose a
    review.

Campaign fixtures come from `test_scfv_annotation`, so the Inspector is tested
against the same realistically shaped output the annotation layer is.

    python lab/scripts/test_binder_inspector.py

Exit 0 all assertions passed, 1 at least one failed.
"""

from __future__ import annotations

import csv
import importlib
import json
import os
import sys
import tempfile
import traceback
import zipfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "lab" / "notebooks"))
sys.path.insert(0, str(REPOSITORY / "lab" / "scripts"))
os.environ["XULAB_BC2_HOME"] = str(REPOSITORY)
os.environ["XULAB_DEPLOYMENT"] = "test"

SCRATCH = Path(tempfile.mkdtemp(prefix="xulab_inspector_test_"))
os.environ["XULAB_PROJECT_ROOT"] = str(SCRATCH / "project")
os.environ["XULAB_RESULTS"] = str(SCRATCH / "project" / "results")
os.environ["XULAB_TARGETS"] = str(SCRATCH / "targets")
os.environ["XULAB_MEMORY"] = str(SCRATCH / "memory.sqlite3")

import xulab_hpc as hpc                                               # noqa: E402
import xulab_store as store_module                                    # noqa: E402
import xulab_library as library                                       # noqa: E402,F401
import xulab_inspector as inspector                                   # noqa: E402
import test_scfv_annotation as fixtures                               # noqa: E402

importlib.reload(hpc)
importlib.reload(store_module)
importlib.reload(library)
importlib.reload(inspector)

CHECKS = {"passed": 0, "failed": 0}
RESULTS = Path(os.environ["XULAB_RESULTS"])
WORLD: dict = {}


def check(condition, description: str) -> None:
    if condition:
        CHECKS["passed"] += 1
    else:
        CHECKS["failed"] += 1
        print(f"FAIL  {description}")


def equal(produced, expected, description: str) -> None:
    check(produced == expected, f"{description}: got {produced!r}, expected {expected!r}")


def build_world() -> dict:
    """Three campaigns: an scFv one, a de novo binder one, and an empty one.

    The scFv campaign's first design carries an epitope label that is
    deliberately wrong (`K999`, which is not in the target file) and a paratope,
    so the verification path is exercised rather than assumed.
    """
    if WORLD:
        return WORLD
    heavy, light = fixtures.designed_scfv()
    other_heavy, other_light = fixtures.designed_scfv(hcdr3="WYRGPFDAYMDVKTGGYS")
    RESULTS.mkdir(parents=True, exist_ok=True)
    WORLD["paratope"] = _loop_labels(heavy, light)
    WORLD["antibody"] = fixtures.write_fixture(RESULTS, "scfv_fixture", "scFv", [
        {"name": "design_a", "chains": [heavy, light], "epitope": "E1,P3,K999",
         "paratope": [WORLD["paratope"]["heavy"], WORLD["paratope"]["light"]]},
        {"name": "design_b", "chains": [other_heavy, other_light], "epitope": "E1,V5"},
        {"name": "design_c", "chains": [heavy, light], "structure": False},
    ], with_target_file=True)
    WORLD["binder"] = fixtures.write_fixture(RESULTS, "binder_fixture", "binder", [
        {"name": "binder_design_1", "chains": ["SPEELLRKAREWAKKHGLSEEEAKKLLEELRK"]},
    ])
    WORLD["empty"] = fixtures.write_fixture(RESULTS, "nothing_accepted", "scFv", [])
    # Registered here as well as in the rediscovery test, so every test has
    # campaign ids to work with whatever order the suite runs them in.
    inspector.rediscover_campaigns()
    return WORLD


def _loop_labels(heavy: str, light: str) -> dict:
    """Paratope labels that really do sit inside a CDR of these sequences.

    Taken from the annotation layer's own loop spans rather than written by
    hand, so the fixture cannot drift out of agreement with the scaffold and
    quietly turn this into a test of unmapped labels.
    """
    reference = hpc.scaffold_reference("scFv")
    found = {}
    for key, sequence in (("heavy", heavy), ("light", light)):
        labels = []
        for domain in hpc.assign_domains([sequence], reference):
            for loop in domain.get("loops", []):
                if loop.get("start") and len(labels) < 2:
                    position = loop["start"] + 1
                    labels.append(f"{sequence[position - 1]}{position}")
        found[key] = ",".join(labels)
    return found


def fingerprint(folder: Path) -> dict:
    """Every file under a campaign folder, with its size and checksum.

    Taken before and compared after, which is how "the campaign's own files were
    not modified" stops being a claim and becomes an assertion.
    """
    return {str(path.relative_to(folder)): (path.stat().st_size,
                                            store_module.checksum(path))
            for path in sorted(folder.rglob("*")) if path.is_file()}


# --------------------------------------------------------------------------- #
# Feature 4: rediscovery
# --------------------------------------------------------------------------- #

def test_rediscovery_records_what_is_on_disk() -> None:
    world = build_world()
    summary = inspector.rediscover_campaigns()
    equal(summary["problems"], [], "sweeping the results root reports no problem")
    check(summary["folders"] >= 3, f"all three fixtures are found: {summary['folders']}")
    names = {entry["name"] for entry in summary["registered"]}
    for expected in ("scfv_fixture", "binder_fixture", "nothing_accepted"):
        check(expected in names, f"{expected} was registered")
    recorded = {entry["name"]: entry for entry in summary["registered"]}
    equal(recorded["scfv_fixture"]["accepted"], 3,
          "the accepted count comes from the campaign's own ranking")
    equal(recorded["scfv_fixture"]["candidates"], 3, "and every ranked design is indexed")
    equal(recorded["nothing_accepted"]["accepted"], 0,
          "a campaign with nothing accepted is recorded as such, not skipped")

    store = store_module.store()
    record = store.campaign_by_results_dir(str(world["antibody"]))
    check(record, "the campaign is findable by its results directory")
    equal(record["modality"], "scFv", "its modality was read from its own metadata")
    equal(record["discovered"], 1, "and it is marked as found on disk, not submitted here")
    check(record["target_path"], "the target file it recorded is noted")
    equal(record["target_sha256"], store_module.checksum(record["target_path"]),
          "with that file's checksum")
    settings = json.loads(record["config_json"])
    check(settings.get("modality") == "scFv",
          "the configuration snapshot is the campaign's own recorded settings")


def test_rediscovery_is_idempotent_and_keeps_reviews() -> None:
    world = build_world()
    store = store_module.store()
    identifier = store.campaign_by_results_dir(str(world["antibody"]))["campaign_id"]
    store.set_review(identifier, "design_a", "shortlisted", "keep this one")
    before = len(store.campaigns())
    before_files = fingerprint(world["antibody"])

    second = inspector.rediscover_campaigns()
    equal(len(store.campaigns()), before,
          "sweeping twice does not create a second record for a campaign")
    check(all(not entry["new"] for entry in second["registered"]),
          "and every campaign is reported as already recorded")
    equal(store.campaign_by_results_dir(str(world["antibody"]))["campaign_id"], identifier,
          "the campaign keeps its id, which is what a review is keyed on")
    equal(store.review(identifier, "design_a")["status"], "shortlisted",
          "so the review survives a re-sweep")
    equal(store.review(identifier, "design_a")["notes"], "keep this one",
          "including its notes")
    equal(fingerprint(world["antibody"]), before_files,
          "and not one byte of the campaign folder was written")


def test_the_history_reports_each_campaign_once() -> None:
    world = build_world()
    store = store_module.store()
    # Its own mark, rather than relying on another test having left one behind.
    store.set_review(store.campaign_by_results_dir(str(world["antibody"]))["campaign_id"],
                     "design_a", "shortlisted")
    columns, rows = inspector.campaign_history()
    equal(len(rows), len({row["results directory"] for row in rows}),
          "each results directory appears once in the history")
    for column in ("campaign", "modality", "target", "job", "status", "accepted",
                   "shortlisted", "commit", "results directory"):
        check(column in columns, f"the history carries a {column!r} column")
    antibody = next(row for row in rows if row["campaign"] == "scfv_fixture")
    equal(antibody["accepted"], 3, "the accepted count is reported")
    check(antibody["shortlisted"] >= 1, "and so is this lab's own shortlist count")
    narrowed = inspector.campaign_history("binder_fixture")[1]
    equal([row["campaign"] for row in narrowed], ["binder_fixture"],
          "the history search narrows to the campaign named")


# --------------------------------------------------------------------------- #
# Feature 5B: the interface mapping
# --------------------------------------------------------------------------- #

def test_a_contacted_residue_is_confirmed_before_it_is_reported() -> None:
    world = build_world()
    target = world["antibody"] / "target.pdb"
    mapping = inspector.target_residue_map(target, "A")
    check(mapping, "the target file's residues are read")
    equal(mapping[("A", 1)], "E", "with each residue's own code")

    mapped = inspector.map_target_contacts("E1,P3,K999,rubbish", target, "A")
    equal([item["label"] for item in mapped["contacts"]], ["E1", "P3"],
          "only the residues that match the target file are reported as contacts")
    check(all(item["verified"] for item in mapped["contacts"]),
          "and each is marked verified")
    unverified = {item["label"]: item["reason"] for item in mapped["unverified"]}
    check("K999" in unverified, "a residue that is not in the target file is not reported "
                                "as a contact")
    check("not present" in unverified["K999"], f"with the reason: {unverified['K999']}")
    check("rubbish" in unverified, "a malformed label is reported too")

    wrong_code = inspector.map_target_contacts("W1", target, "A")
    equal(wrong_code["contacts"], [],
          "a label whose residue code disagrees with the file is not placed")
    check("not W" in wrong_code["unverified"][0]["reason"],
          f"and the disagreement is named: {wrong_code['unverified'][0]['reason']}")

    equal(mapped["sequence_positions"][0],
          "E1 (position 1 of the 7 residues present in chain A)",
          "each contact is mapped into the target sequence")


def test_an_unreadable_target_is_said_so_not_papered_over() -> None:
    mapped = inspector.map_target_contacts("E1,P3", SCRATCH / "no_such_target.pdb", "A")
    check(mapped["note"], "an unreadable target file produces a note")
    check("could not be checked" in mapped["note"],
          f"saying the contacts were not verified: {mapped['note']}")
    equal([item["label"] for item in mapped["contacts"]], ["E1", "P3"],
          "the pipeline's own labels are still passed through")
    check(not any(item["verified"] for item in mapped["contacts"]),
          "but none of them is marked verified")
    equal(mapped["sequence_positions"], [],
          "and none is placed in a sequence it could not be read against")


def test_hotspot_coverage_is_measured_or_declared_absent() -> None:
    world = build_world()
    target = world["antibody"] / "target.pdb"
    covered = inspector.map_target_contacts("E1,P3", target, "A", hotspots="A1,A5")
    equal(covered["hotspots"], ["A1", "A5"], "the requested hotspots are reported")
    equal(covered["covered"], ["E1"], "the hotspot that is contacted is named")
    check(covered["missed"], "and so is the one that is not")
    check("1 of 2 requested hotspot" in covered["coverage_note"],
          f"the coverage is counted: {covered['coverage_note']}")
    check("not a measured epitope" in covered["coverage_note"],
          "and is not described as a measured epitope")

    none_asked = inspector.map_target_contacts("E1", target, "A", hotspots="")
    equal(none_asked["covered"], [], "with no hotspots requested there is nothing to cover")
    check("No hotspots were requested" in none_asked["coverage_note"],
          "and the report says so rather than showing 0%")


# --------------------------------------------------------------------------- #
# Feature 5: the candidate record
# --------------------------------------------------------------------------- #

def test_a_candidate_record_carries_all_four_parts() -> None:
    world = build_world()
    store = store_module.store()
    identifier = store.campaign_by_results_dir(str(world["antibody"]))["campaign_id"]
    store.set_review(identifier, "design_a", "shortlisted", "keep this one")
    campaign = hpc.load_campaign(world["antibody"])
    records = inspector.candidate_records(campaign, limit=10, campaign_id=identifier)
    equal(len(records), 3, "every accepted design gets a record")

    first = records[0]
    for part in ("identity", "binding", "sequences", "review"):
        check(part in first, f"the record carries its {part} block")

    identity = first["identity"]
    equal(identity["design"], "design_a", "A: the candidate id is the design's own")
    equal(identity["rank"], "1", "A: with its rank")
    equal(identity["modality"], "scFv", "A: and the modality the campaign ran")
    check(identity["accepted"], "A: acceptance status is carried")
    check("not evidence of binding" in identity["acceptance_note"],
          "A: and acceptance is not described as evidence of binding")

    binding = first["binding"]
    equal(binding["target_name"], "fixture_target", "B: the target is named")
    equal(binding["target_chain"], "A", "B: with its chain")
    equal([item["label"] for item in binding["target_contacts"]], ["E1", "P3"],
          "B: the confirmed interface residues on the target")
    check(binding["target_unverified"], "B: and the one that could not be confirmed")
    check(binding["sequence_positions"], "B: mapped into the target sequence")
    check(binding["confidence"].get("i_pDAE"), "B: with the confidence readings")
    check(binding["interface"].get("Interface_Residues"), "B: and the interface metrics")
    paratope = {domain["domain"]: domain for domain in binding["binder_contacts"]}
    equal(set(paratope), {"VH", "VL"}, "B: the paratope is split by domain")
    check(paratope["VH"]["contacts"] >= 1,
          f"B: and the VH contacts are placed: {paratope['VH']}")

    sequences = first["sequences"]
    check(sequences["full"], "C: the model's own sequence is carried")
    equal(len(sequences["chains"]), 2, "C: split into its chains")
    domains = {domain["domain"]: domain for domain in sequences["domains"]}
    equal(set(domains), {"VH", "VL"}, "C: with VH and VL named")
    check(domains["VH"]["sequence"] in sequences["full"],
          "C: and each domain's sequence is part of the model's own output")
    loops = {loop["name"] for loop in domains["VH"]["loops"]}
    check({"HCDR1", "HCDR2", "HCDR3"} <= loops, f"C: the CDR loops are annotated: {loops}")
    check(sequences["hcdr3"].get("sequence"), "C: and the Kabat HCDR3 is located")
    check("does NOT include" in sequences["construct_note"],
          "C: the construct caveat is attached to every candidate")

    equal(first["review"]["status"], "shortlisted",
          "the review recorded earlier is read back onto the record")


def test_nothing_is_synthesised_and_nothing_is_padded() -> None:
    world = build_world()
    campaign = hpc.load_campaign(world["antibody"])
    ranked_sequences = {(row.get("Binder_Sequence") or "").strip()
                        for row in campaign.ranked}
    records = inspector.candidate_records(campaign, limit=50)
    equal(len(records), 3, "asking for 50 candidates from a campaign with 3 returns 3")
    for record in records:
        check(record["sequences"]["full"] in ranked_sequences,
              f"{record['identity']['design']}'s sequence comes from the ranking CSV")
        for domain in record["sequences"]["domains"]:
            sequence = domain.get("sequence") or ""
            check(not sequence or sequence in record["sequences"]["full"],
                  f"{domain.get('domain')} is a substring of the model's own output")

    empty = inspector.candidate_records(hpc.load_campaign(world["empty"]), limit=10)
    equal(empty, [], "a campaign with nothing accepted yields no candidate at all")


def test_the_printed_candidate_carries_every_caveat() -> None:
    world = build_world()
    campaign = hpc.load_campaign(world["antibody"])
    text = "\n".join(inspector.candidate_lines(
        inspector.candidate_records(campaign, limit=1)[0]))
    for expected in ("A. CANDIDATE", "B. WHERE IT BINDS ON THE TARGET",
                     "C. SEQUENCES TO EVALUATE EXPERIMENTALLY",
                     "WHAT THIS SEQUENCE IS NOT", "NOT CONFIRMED",
                     "not a mapped epitope", "not affinity"):
        check(expected in text, f"the printed candidate says {expected!r}")
    for forbidden in ("KD", "EC50", "affinity of", "validated binder", "confirmed binding"):
        check(forbidden not in text, f"and never says {forbidden!r}")


def test_a_candidates_fasta_is_its_own_sequence() -> None:
    world = build_world()
    campaign = hpc.load_campaign(world["antibody"])
    record = inspector.candidate_records(campaign, limit=1)[0]
    text = inspector.candidate_fasta(record)
    equal(text.count(">"), 2, "an scFv candidate gives one record per variable domain")
    check(">design_a_VH" in text, "named by the domain the framework identified")
    check(">design_a_VL" in text, "for both domains")
    for line in text.splitlines():
        if line.startswith(">"):
            check("rank=" in line, "each header carries the rank")
            continue
        check(line in record["sequences"]["full"],
              "and every sequence line is part of the model's own output")


def test_the_de_novo_binder_path_is_unaffected() -> None:
    world = build_world()
    store = store_module.store()
    identifier = store.campaign_by_results_dir(str(world["binder"]))["campaign_id"]
    campaign = hpc.load_campaign(world["binder"])
    before = fingerprint(world["binder"])
    records = inspector.candidate_records(campaign, limit=10, campaign_id=identifier)
    equal(len(records), 1, "the binder campaign's single accepted design is read")
    record = records[0]
    equal(record["identity"]["modality"], "binder", "its modality is the binder one")
    equal([domain["domain"] for domain in record["sequences"]["domains"]], ["chain 1"],
          "a de novo binder gets no VH/VL annotation, which is correct")
    equal(record["sequences"]["hcdr3"], {}, "and no HCDR3 is claimed")
    equal(record["sequences"]["full"], "SPEELLRKAREWAKKHGLSEEEAKKLLEELRK",
          "its sequence is the model's own")
    text = inspector.candidate_fasta(record)
    equal(text.count(">"), 1, "its FASTA has one record")
    equal(fingerprint(world["binder"]), before,
          "and reading it modified nothing in the campaign folder")


def test_the_3d_view_refuses_rather_than_guesses() -> None:
    world = build_world()
    campaign = hpc.load_campaign(world["antibody"])
    records = inspector.candidate_records(campaign, limit=10)
    missing = next(record for record in records
                   if record["identity"]["design"] == "design_c")
    equal(missing["identity"]["structure_path"], "",
          "a ranked design with no complex file has no structure path")
    try:
        inspector.show_candidate(campaign, missing)
        check(False, "a missing complex file should be refused")
    except RuntimeError as failure:
        check("no complex file on disk" in str(failure),
              f"a missing complex file is refused readably: {failure}")

    present = records[0]
    try:
        _view, notes = inspector.show_candidate(campaign, present,
                                                highlight=("epitope", "paratope", "CDRs"))
        check(any("epitope" in note for note in notes), "the epitope is reported as drawn")
        check(any("K999" in note for note in notes),
              "and the unconfirmed label is reported as not drawn")
    except RuntimeError as failure:
        check("py3Dmol" in str(failure),
              f"or a missing py3Dmol is a readable message: {failure}")

    try:
        inspector.compare_candidates(campaign, [missing])
        check(False, "comparing only file-less candidates should be refused")
    except RuntimeError as failure:
        check("no accepted complex files" in str(failure) or "py3Dmol" in str(failure),
              f"and is refused readably: {failure}")


# --------------------------------------------------------------------------- #
# Feature 7: the review package
# --------------------------------------------------------------------------- #

def test_the_review_package_holds_what_a_wet_lab_needs() -> None:
    world = build_world()
    store = store_module.store()
    identifier = store.campaign_by_results_dir(str(world["antibody"]))["campaign_id"]
    store.set_review(identifier, "design_a", "shortlisted", "PI: order this first")
    store.set_review(identifier, "design_b", "rejected", "off-epitope")
    campaign = hpc.load_campaign(world["antibody"])
    before = fingerprint(world["antibody"])

    built = inspector.review_package(campaign, campaign_id=identifier, limit=10,
                                     destination=SCRATCH / "package")
    equal(built["problems"], [], "the package is built without a problem")
    equal(built["candidates"], 3, "every accepted candidate is in it")
    folder = Path(built["folder"])
    names = set(built["files"])

    for expected in ("scfv_fixture_candidate_summary.csv", "scfv_fixture_binders.fasta",
                     "scfv_fixture_CDRs.csv", "scfv_fixture_interface_residues.csv",
                     "scfv_fixture_candidate_reviews.json",
                     "scfv_fixture_reproducibility.json", "scfv_fixture_report.html",
                     "scfv_fixture_SEQUENCES_READ_THIS_FIRST.txt",
                     "scfv_fixture_target.fasta", "Ranked.csv"):
        check(expected in names, f"the package contains {expected}")
    check(any(name.startswith("structures/") and name.endswith(".cif") for name in names),
          "the original structures are copied in")

    equal(fingerprint(world["antibody"]), before,
          "and building the package modified nothing in the campaign folder")

    with (folder / "scfv_fixture_candidate_summary.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    equal(len(rows), 3, "the summary has one row per candidate")
    by_design = {row["design"]: row for row in rows}
    equal(by_design["design_a"]["review_status"], "shortlisted",
          "each row carries this lab's review")
    equal(by_design["design_a"]["review_notes"], "PI: order this first",
          "and the notes")
    check(by_design["design_a"]["VH_sequence"], "with the VH sequence")
    check(by_design["design_a"]["VL_sequence"], "and the VL sequence")
    check(by_design["design_a"]["HCDR3_Kabat"], "and the Kabat HCDR3")
    equal(by_design["design_a"]["contacted_target_residues"], "E1,P3",
          "and only the confirmed contacted residues")

    with (folder / "scfv_fixture_interface_residues.csv").open(encoding="utf-8") as handle:
        contacts = list(csv.DictReader(handle))
    check(any(row["confirmed_against_file"].startswith("NO") for row in contacts),
          "the contact table marks the unconfirmed label as unconfirmed")
    check(any(row["side"] == "target" for row in contacts), "it covers the target side")
    check(any(row["side"] == "binder" for row in contacts), "and the binder side")
    check(any(row["in_loop"] in ("HCDR1", "HCDR2", "HCDR3", "LCDR1", "LCDR2", "LCDR3")
              for row in contacts),
          "and names the loop a binder contact falls in")

    reproducibility = json.loads((folder / "scfv_fixture_reproducibility.json")
                                 .read_text(encoding="utf-8"))
    for key in ("campaign_id", "results_directory", "deployment", "project_root",
                "source_tree", "git_commit", "target_file", "target_sha256",
                "configuration_snapshot", "accepted_designs", "what_this_is_not"):
        check(key in reproducibility, f"the reproducibility record names {key}")
    check(any("Not an experimental result" in note
              for note in reproducibility["what_this_is_not"]),
          "and states that it is not an experimental result")

    reviews = json.loads((folder / "scfv_fixture_candidate_reviews.json")
                         .read_text(encoding="utf-8"))
    equal({entry["design"] for entry in reviews["reviews"]},
          {"design_a", "design_b", "design_c"}, "every candidate's review is exported")
    check("campaign's own files were not modified" in reviews["note"],
          "and the file says the campaign was not modified to hold them")

    sequences_note = (folder / "scfv_fixture_SEQUENCES_READ_THIS_FIRST.txt").read_text(
        encoding="utf-8")
    check("MODEL-GENERATED" in sequences_note,
          "the sequence note distinguishes model-generated from expression-ready")
    check("expression-ready construct" in sequences_note
          and "None of them is an" in sequences_note,
          "saying explicitly that none of them is an expression-ready construct")
    check("No affinity, no KD, no EC50" in sequences_note,
          "and records that no affinity has been measured")

    report = (folder / "scfv_fixture_report.html").read_text(encoding="utf-8")
    check(report.startswith("<!doctype html>"), "the HTML report is a standalone document")
    check("http://" not in report and "https://" not in report,
          "with no external resource, so it opens offline")
    check("design_a" in report and "shortlisted" in report,
          "it names the candidates and their review states")
    check("computational predictions" in report,
          "and leads with the fact that these are predictions")
    for forbidden in ("<script", "KD =", "measured affinity"):
        check(forbidden not in report, f"and contains no {forbidden!r}")

    check(built["zip"] and Path(built["zip"]).is_file(), "a zip is written")
    with zipfile.ZipFile(built["zip"]) as bundle:
        inside = bundle.namelist()
    check(all(name.startswith("scfv_fixture_review/") for name in inside),
          "every zip entry sits under one folder")
    check(any(name.endswith(".cif") for name in inside), "including the structures")


def test_a_shortlist_only_package_contains_only_the_shortlist() -> None:
    world = build_world()
    store = store_module.store()
    identifier = store.campaign_by_results_dir(str(world["antibody"]))["campaign_id"]
    store.set_review(identifier, "design_a", "shortlisted")
    store.set_review(identifier, "design_b", "rejected")
    store.set_review(identifier, "design_c", "not reviewed")
    campaign = hpc.load_campaign(world["antibody"])
    built = inspector.review_package(campaign, campaign_id=identifier, limit=10,
                                     shortlisted_only=True,
                                     destination=SCRATCH / "shortlist_package")
    equal(built["candidates"], 1, "only the shortlisted candidate is packaged")
    with (Path(built["folder"]) / "scfv_fixture_candidate_summary.csv").open(
            encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    equal([row["design"] for row in rows], ["design_a"],
          "and the summary holds only it")


def test_an_empty_package_says_so_rather_than_inventing() -> None:
    world = build_world()
    campaign = hpc.load_campaign(world["empty"])
    built = inspector.review_package(campaign, limit=10,
                                     destination=SCRATCH / "empty_package")
    equal(built["candidates"], 0, "a campaign with nothing accepted packages nothing")
    equal(len(built["files"]), 1, "and writes exactly one file")
    text = (Path(built["folder"]) / built["files"][0]).read_text(encoding="utf-8")
    check("No candidate is in this package" in text, "which says the package is empty")
    check("Nothing was substituted" in text, "and that nothing was invented to fill it")
    check("ordinary outcome, not a failure" in text,
          "and that zero accepted designs is an ordinary outcome")


def test_the_summary_columns_never_promise_an_experiment() -> None:
    joined = " ".join(inspector.SUMMARY_COLUMNS).lower()
    for forbidden in ("affinity", "kd", "ec50", "binds", "validated_binding", "potency"):
        check(forbidden not in joined.split(),
              f"no summary column is called {forbidden!r}")
    for expected in ("review_status", "contacted_target_residues", "hotspots_contacted",
                     "VH_sequence", "VL_sequence", "HCDR3_Kabat"):
        check(expected in inspector.SUMMARY_COLUMNS,
              f"the summary carries a {expected} column")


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
