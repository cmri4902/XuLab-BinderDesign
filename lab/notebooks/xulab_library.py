"""Xu Lab BindCraft2 - offline target library, validation and 3D preview.

Feature 1 (offline target library) and Feature 2 (target validation and preview).

Why this exists
---------------
The compute nodes of the CMRI HPC have no reliable route to the internet, so
the notebook's RCSB search and PDB-ID download were a route that failed on the
machine the platform actually runs on. They are gone from the interface. What
replaces them is a library of structure files already on the cluster, plus every
local import route the notebook already had: an upload, a pasted sequence, an
absolute path, and the shipped presets. Nothing that worked offline was removed.

The library is in two halves, and the difference matters:

  * **discovered files** - whatever `.pdb`, `.cif` and `.fasta` files are sitting
    in the configured library directories. These are raw files. Nothing is known
    about them until one is read, and a discovered file is never presented as a
    prepared target.
  * **prepared targets** - records in the persistent store, each naming the
    chain that was selected, the sequence that came out, the checksums of both
    the original and the prepared file, and the structural metadata. These are
    reusable across kernel restarts.

A prepared target is never reported as *tested*. `tested` is a separate flag in
the store that only an explicit call sets, with a note naming its evidence. A
target that has been prepared, validated and saved has still never been through
a campaign, and the library says so on every row.

The original is never lost
--------------------------
An import keeps the bytes it was given under `targets/uploads/` or wherever they
already were, and writes the single-chain selection to a *separate* file under
`targets/prepared/`. Both paths and both checksums are recorded. Re-deriving a
target from its original is therefore always possible, and a prepared file is
never mistaken for a deposited structure.

Residue numbering
-----------------
Nothing here renumbers anything, ever. `hpc.prepare_target` keeps the source
file's author numbering, and every residue list, hotspot, coldspot and 3D
highlight in this module is expressed in that same numbering. The validation
report prints the numbering range explicitly so a hotspot can be typed with
confidence.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import xulab_hpc as hpc
import xulab_store as store_module

# Extensions the library will pick up. Deliberately the same set the upload
# route accepts, so a file that can be uploaded can also be dropped into a
# library directory and found.
STRUCTURE_SUFFIXES = (".pdb", ".ent", ".cif", ".mmcif")
SEQUENCE_SUFFIXES = (".fasta", ".fa", ".faa", ".seq")
LIBRARY_SUFFIXES = STRUCTURE_SUFFIXES + SEQUENCE_SUFFIXES

# Directories a discovery sweep looks in. `XULAB_TARGET_LIBRARY` is a
# path-separator-joined list that overrides the defaults outright; otherwise the
# defaults are the deployment's own targets root (where this platform writes),
# the repository's committed example targets, and the upstream shipped presets.
# Every one of them is read-only as far as discovery is concerned.
MAX_DISCOVERY_DEPTH = 3


def library_roots() -> list[Path]:
    override = os.environ.get("XULAB_TARGET_LIBRARY", "").strip()
    if override:
        separator = ";" if os.name == "nt" and ";" in override else os.pathsep
        return [Path(part).expanduser() for part in override.split(separator) if part.strip()]
    return [Path(hpc.TARGETS_ROOT),
            Path(hpc.TARGETS_ROOT) / "library",
            Path(hpc.SOURCE_TREE) / "lab" / "targets",
            Path(hpc.PRESETS) / "target"]


def prepared_root() -> Path:
    """Where this platform writes its single-chain targets.

    A directory of its own, so a prepared file is never confused with an
    original and a sweep of the uploads directory never finds derived files.
    """
    return Path(hpc.TARGETS_ROOT) / "prepared"


# --------------------------------------------------------------------------- #
# Feature 1: discovery
# --------------------------------------------------------------------------- #

_DISCOVERED: dict = {"roots": [], "files": [], "problems": []}


def discover_files(refresh: bool = False) -> dict:
    """Every structure and sequence file in the configured library directories.

    {"roots", "files": [{path, name, format, bytes, root, chains}], "problems"}.
    The result is cached in the module so a dropdown can be rebuilt without a
    filesystem sweep; `refresh=True` is what the Refresh Target Library button
    calls. Chain letters are read only for coordinate files small enough that
    reading them is cheap, and a file that cannot be read keeps its row with the
    reason, rather than disappearing from the list.
    """
    if _DISCOVERED["files"] and not refresh:
        return dict(_DISCOVERED)
    roots, files, problems = [], [], []
    seen: set = set()
    prepared = prepared_root().resolve() if prepared_root().exists() else None
    for root in library_roots():
        try:
            if not root.is_dir():
                continue
            resolved = root.resolve()
        except OSError as failure:
            problems.append(f"{root}: {failure}")
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        roots.append(str(root))
        for path in _walk(root, problems):
            if path.suffix.lower() not in LIBRARY_SUFFIXES:
                continue
            try:
                size = path.stat().st_size
            except OSError as failure:
                problems.append(f"{path}: {failure}")
                continue
            kind = hpc.structure_format(path)
            # A file this platform itself prepared is labelled as such, so the
            # dropdown never implies a derived single-chain file is a deposit.
            derived = bool(prepared and prepared in path.resolve().parents)
            files.append({"path": str(path), "name": path.name, "format": kind,
                          "bytes": size, "root": str(root), "derived": derived,
                          "stem": path.stem})
    files.sort(key=lambda item: (item["name"].lower(), item["path"]))
    _DISCOVERED.update({"roots": roots, "files": files, "problems": problems})
    return dict(_DISCOVERED)


def _walk(root: Path, problems: list) -> list[Path]:
    """Files under `root`, no deeper than MAX_DISCOVERY_DEPTH, symlinks not followed.

    A bounded walk, because a targets root on project storage can sit beside
    results directories holding tens of thousands of files and an unbounded
    sweep would hang the cell that calls it.
    """
    found: list[Path] = []
    stack = [(root, 0)]
    while stack:
        folder, depth = stack.pop()
        try:
            entries = sorted(folder.iterdir())
        except OSError as failure:
            problems.append(f"{folder}: {failure}")
            continue
        for entry in entries:
            try:
                if entry.is_symlink():
                    continue
                if entry.is_dir():
                    # Results and exports are campaign output, not a target library.
                    if depth < MAX_DISCOVERY_DEPTH and entry.name not in (
                            "exports", "results", "logs", "tmp", "cache", "__pycache__"):
                        stack.append((entry, depth + 1))
                elif entry.is_file():
                    found.append(entry)
            except OSError as failure:
                problems.append(f"{entry}: {failure}")
    return found


def library_options(search: str = "", refresh: bool = False) -> dict:
    """What the searchable target dropdown shows.

    Two labelled groups, prepared targets first because a reusable record beats
    a raw file, then the discovered files. Each option's value is a dict the
    caller can act on without a second lookup.

    The search text filters both halves with the same plain substring match, so
    typing "cd19" narrows the list rather than searching a service.
    """
    store = store_module.store()
    text = search.strip().lower()
    prepared = store.targets(search)
    discovered = discover_files(refresh=refresh)
    files = [item for item in discovered["files"]
             if not text or text in f"{item['name']} {item['path']}".lower()]

    options: list = []
    for record in prepared:
        tested = ("used by a campaign" if record.get("tested")
                  else "never used by a campaign")
        chain = f" chain {record['chain']}" if record.get("chain") else ""
        options.append((
            f"[prepared] {record['name']}{chain} - {record.get('residue_count', 0)} residues "
            f"({tested})",
            {"kind": "prepared", "target_id": record["target_id"], "record": record}))
    for item in files:
        label = "[library]" if not item["derived"] else "[library, prepared earlier]"
        options.append((
            f"{label} {item['name']} - {item['format'] or 'unrecognised'}, "
            f"{item['bytes'] / 1024:.0f} kB  ({item['root']})",
            {"kind": "file", "path": item["path"], "record": item}))

    return {"options": options, "prepared_count": len(prepared), "file_count": len(files),
            "roots": discovered["roots"], "problems": discovered["problems"],
            "store_available": store.status.opened,
            "store_problems": store.status.problems}


def library_summary(refresh: bool = False) -> str:
    """A readable account of the library, for the notebook to print."""
    found = library_options(refresh=refresh)
    lines = [f"prepared targets in the library : {found['prepared_count']}",
             f"structure / sequence files found: {found['file_count']}",
             "library directories searched    :"]
    lines += [f"  {root}" for root in found["roots"]] or ["  (none of the configured "
                                                          "directories exists yet)"]
    if not found["store_available"]:
        lines.append("")
        lines.append("The persistent library is UNAVAILABLE, so prepared targets cannot be "
                     "saved or reused:")
        lines += [f"  {problem}" for problem in found["store_problems"]]
    for problem in found["problems"]:
        lines.append(f"problem: {problem}")
    if found["prepared_count"]:
        lines.append("")
        lines.append("A prepared target is a file this platform wrote and recorded. It is NOT "
                     "evidence that a campaign has ever run against it: each row says whether "
                     "it has been used, and nothing marks a target tested on its own.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Feature 2: validation report
# --------------------------------------------------------------------------- #

def parse_residue_list(text: str, chain: str = "") -> dict:
    """A hotspot/coldspot string turned into chain-qualified residue numbers.

    Accepts `A162`, `162`, `A219-222`, `219-222` and comma or whitespace
    separated mixtures of them, which is the syntax the notebook has always
    taken and the syntax BindCraft2 reads. `chain` supplies the letter for an
    unqualified number.

    {"residues": [(chain, number)], "text": normalised, "problems": [...]}.
    An unparseable fragment is reported, never dropped in silence - a typo in a
    hotspot list steers the whole campaign at the wrong patch of the protein.
    """
    result: dict = {"residues": [], "text": "", "problems": []}
    pieces = [piece for piece in re.split(r"[,\s;]+", str(text or "")) if piece]
    for piece in pieces:
        match = re.fullmatch(r"([A-Za-z]?)(-?\d+)(?:\s*-\s*([A-Za-z]?)(-?\d+))?", piece)
        if not match:
            result["problems"].append(f"{piece!r} is not a residue or a range "
                                      "(expected forms: A162, 162, A219-222)")
            continue
        letter = match.group(1) or chain
        start = int(match.group(2))
        if match.group(4) is None:
            result["residues"].append((letter, start))
            continue
        end = int(match.group(4))
        if match.group(3) and match.group(3) != letter:
            result["problems"].append(f"{piece!r} spans two chains, which is not supported; "
                                      "write one range per chain")
            continue
        if end < start:
            start, end = end, start
        if end - start > 500:
            result["problems"].append(f"{piece!r} spans {end - start + 1} residues, which is "
                                      "too wide to be an interface; it was not expanded")
            continue
        result["residues"] += [(letter, number) for number in range(start, end + 1)]
    seen: set = set()
    ordered = [item for item in result["residues"]
               if not (item in seen or seen.add(item))]
    result["residues"] = ordered
    result["text"] = ",".join(f"{letter}{number}" if letter else str(number)
                              for letter, number in ordered)
    return result


def residue_choices(path, chain: str = "") -> list[tuple]:
    """(label, (chain, number)) for every residue actually present in a chain.

    This is the validated list the interface selects hotspots from when clicking
    in the 3D viewer is not available. Because it is built from the coordinates,
    a residue that the depositors did not model cannot be chosen - which is the
    single most common way a hotspot list ends up meaningless.
    """
    choices: list[tuple] = []
    for entry in hpc.chain_inventory(path):
        if chain and entry["chain"] != chain:
            continue
        if not entry.get("polymer"):
            continue
        numbers = []
        for start, end in entry["segments"]:
            numbers += list(range(start, end + 1))
        for index, number in enumerate(numbers):
            code = entry["sequence"][index] if index < len(entry["sequence"]) else "X"
            choices.append((f"{entry['chain']}{number} {code}", (entry["chain"], number)))
    return choices


def validation_report(path, chain: str = "", hotspots: str = "",
                      coldspots: str = "") -> dict:
    """Everything that should be known about a target before a GPU is spent on it.

    Feature 2's data, as one dict. Nothing here writes a file or alters the
    structure, and nothing is renumbered: every number quoted is the source
    file's own author numbering.

    Keys: path, format, chains (the full inventory), chain, chain_note,
    sequence, numbering, declared_unobserved, coordinate_gaps, hetero,
    modifications, hotspots, coldspots, geometry, limitations, problems.
    """
    located = Path(path)
    report: dict = {"path": str(located), "format": "", "chains": [], "chain": "",
                    "chain_note": "", "sequence": "", "numbering": "",
                    "declared_unobserved": {}, "coordinate_gaps": [], "hetero": {},
                    "modifications": [], "hotspots": {}, "coldspots": {},
                    "geometry": [], "limitations": [], "problems": []}
    described = hpc.describe_structure(located, chain)
    report["format"] = described["format"]
    report["problems"] += described["problems"]
    report["chains"] = described["chains"]
    if described["problems"]:
        return report

    if described["format"] == "fasta":
        report["chain_note"] = described["chain_note"]
        report["sequence"] = described["chains"][0]["sequence"] if described["chains"] else ""
        report["numbering"] = ("1-%d, assigned by position in the FASTA record: a sequence "
                               "target has no deposited numbering"
                               % len(report["sequence"]) if report["sequence"] else "")
        report["limitations"] = [
            "This is a sequence target, not a structure. BindCraft2 predicts the target's own "
            "fold as part of the campaign, so the binding site cannot be inspected here and "
            "hotspots given against it refer to predicted, not deposited, coordinates.",
            "No chain, coverage, missing-residue or modification report is possible from a "
            "FASTA file, because none of that information is in one."]
        return report

    report["chain"] = described["chain"]
    report["chain_note"] = described["chain_note"]
    report["declared_unobserved"] = described["declared_unobserved"]
    report["modifications"] = described["differences"]

    inventory = {entry["chain"]: entry for entry in described["chains"]}
    selected = inventory.get(described["chain"], {})
    if selected:
        report["sequence"] = selected.get("sequence", "")
        report["coordinate_gaps"] = selected.get("gaps", [])
        report["hetero"] = selected.get("hetero", {})
        report["numbering"] = (f"{selected.get('first')}-{selected.get('last')} as deposited, "
                               f"{selected.get('residue_count', 0)} residues present; segments "
                               f"{hpc.span_text(selected.get('segments', []))}")

    working_chain = described["chain"] or chain
    report["hotspots"] = parse_residue_list(hotspots, working_chain)
    report["coldspots"] = parse_residue_list(coldspots, working_chain)
    report["problems"] += [f"hotspots: {problem}" for problem in report["hotspots"]["problems"]]
    report["problems"] += [f"coldspots: {problem}" for problem in report["coldspots"]["problems"]]

    # A named residue that is not in the coordinates is the error worth catching
    # before submission: BindCraft2 cannot steer at a residue that is not there.
    present = {(entry["chain"], number)
               for entry in described["chains"] if entry.get("polymer")
               for start, end in entry["segments"] for number in range(start, end + 1)}
    for label, key in (("hotspot", "hotspots"), ("coldspot", "coldspots")):
        absent = [f"{letter}{number}" for letter, number in report[key]["residues"]
                  if (letter, number) not in present]
        if absent:
            report["problems"].append(
                f"{label}(s) not present in this file's coordinates: {', '.join(absent[:20])}"
                + (f" and {len(absent) - 20} more" if len(absent) > 20 else "")
                + ". They are either outside the modelled range or in an unmodelled gap, so "
                  "nothing can bind there in this structure.")

    if working_chain and report["hotspots"]["residues"]:
        numbers = [number for letter, number in report["hotspots"]["residues"]
                   if not letter or letter == working_chain]
        if numbers:
            report["geometry"] = hpc.geometry_notes(located, working_chain, numbers)

    report["limitations"] = _limitations(report, selected, described)
    return report


def _limitations(report: dict, selected: dict, described: dict) -> list[str]:
    """The structural caveats this file carries, stated rather than implied."""
    notes: list[str] = []
    polymers = [entry for entry in described["chains"] if entry.get("polymer")]
    if len(polymers) > 1:
        notes.append(
            f"This file holds {len(polymers)} polymer chains "
            f"({', '.join(entry['chain'] for entry in polymers)}). Only the selected chain is "
            "written to the target file; any partner chain's contribution to the surface is "
            "removed with it, so a site that is buried by a partner in the deposit will look "
            "exposed to the design run.")
    if selected.get("gaps"):
        notes.append(
            f"Unmodelled residues inside the selected chain: "
            f"{hpc.span_text(selected['gaps'])}. These loops are absent from the coordinates and "
            "are left absent - nothing is modelled in. A binder designed across such a gap is "
            "designed against a surface that is not actually described by this structure.")
    declared = report["declared_unobserved"].get(report["chain"] or "", [])
    if declared:
        observed = {number for start, end in selected.get("segments", [])
                    for number in range(start, end + 1)}
        unplaced = sorted(set(declared) - observed)
        if unplaced:
            notes.append(
                f"The depositors declare {len(unplaced)} residue(s) of this chain as unobserved "
                f"({hpc.span_text(hpc.residue_spans(unplaced))}), which agrees with the "
                "coordinates. The construct was longer than what was resolved.")
    # With a chain selected, the heteroatoms that matter are that chain's. With
    # none selected yet, the file's are still worth naming: Feature 2 asks for
    # the non-protein atoms, and a reader choosing a chain wants to know a
    # cofactor is in the file before they pick.
    hetero = dict(report["hetero"])
    scope = "the selected chain"
    if not hetero:
        for entry in described["chains"]:
            for name, count in (entry.get("hetero") or {}).items():
                hetero[name] = hetero.get(name, 0) + count
        scope = "this file (no chain selected yet, so this is every chain's)"
    if hetero:
        notes.append(
            f"Non-protein atoms on {scope}: "
            + ", ".join(f"{name} x{count}" for name, count in sorted(hetero.items()))
            + ". All of them are removed when the target is prepared. If any of them is a "
              "glycan, a metal or a cofactor that shapes the epitope, the prepared target no "
              "longer carries it.")
    if report["modifications"]:
        notes.append(
            f"The file declares {len(report['modifications'])} engineered difference(s) from its "
            "reference sequence (mutations, expression tags or cloning artefacts). The target is "
            "written as deposited, so those differences are designed against.")
    if selected.get("insertion_codes"):
        notes.append(
            f"Insertion codes present: {', '.join(selected['insertion_codes'])}. The prepared "
            "file keeps the author numbering, so hotspots must be written in it.")
    notes.append(
        "NOT ESTABLISHED by any of the above: whether the chosen site is reachable on a cell. "
        "Membrane proximity, partner-protein occlusion, glycan shielding and expression context "
        "are not properties of a soluble fragment's coordinates. That judgement comes from the "
        "biology, not from this report.")
    return notes


def report_lines(report: dict) -> list[str]:
    """The validation report as the lines the notebook prints.

    Kept here rather than in the notebook so the wording is reviewable, testable
    and identical wherever it is shown.
    """
    lines = [f"file     : {report['path']}",
             f"format   : {report['format'] or 'unrecognised'}"]
    for problem in report["problems"]:
        lines.append(f"PROBLEM  : {problem}")
    if report["format"] == "fasta":
        lines.append(f"note     : {report['chain_note']}")
        lines.append(f"sequence : {report['sequence'] or '(none read)'}")
        lines.append(f"numbering: {report['numbering'] or '(none)'}")
    else:
        lines.append("")
        lines.append("chains present in the coordinates:")
        for entry in report["chains"]:
            if not entry.get("polymer"):
                lines.append(f"  {entry['chain']}  heteroatoms only "
                             f"({entry.get('atoms', 0)} atoms)")
                continue
            lines.append(f"  {entry['chain']}  {entry['residue_count']:>5} residues  "
                         f"{entry['first']}-{entry['last']}")
            lines.append(f"       segments : {hpc.span_text(entry['segments'])}")
            if entry["gaps"]:
                lines.append(f"       absent   : {hpc.span_text(entry['gaps'])}  "
                             "(not modelled by the depositors; left absent)")
            if entry["hetero"]:
                lines.append("       hetero   : " + ", ".join(
                    f"{name} x{count}" for name, count in sorted(entry["hetero"].items())))
            if entry["insertion_codes"]:
                lines.append(f"       insertion codes : {', '.join(entry['insertion_codes'])}")
        lines.append("")
        lines.append(f"selected chain : {report['chain'] or '(none - choose one)'}")
        lines.append(f"  note         : {report['chain_note']}")
        lines.append(f"  numbering    : {report['numbering'] or '(no chain selected)'}")
        lines.append(f"  sequence     : {report['sequence'] or '(no chain selected)'}")
        if report["modifications"]:
            lines.append(f"  declared engineered differences: {len(report['modifications'])}")
            for difference in report["modifications"][:10]:
                lines.append(f"    chain {difference['chain'] or '?'}  "
                             f"{difference['residue']}{difference['number']} vs "
                             f"{difference['database']} {difference['accession']} "
                             f"{difference['reference_residue']}{difference['reference_number']}"
                             f"  {difference['note']}")
            if len(report["modifications"]) > 10:
                lines.append(f"    ... and {len(report['modifications']) - 10} more")
        else:
            lines.append("  declared engineered differences: none "
                         "(which is not proof the construct is wild type)")
    if report["hotspots"].get("text"):
        lines.append("")
        lines.append(f"hotspots  : {report['hotspots']['text']} "
                     f"({len(report['hotspots']['residues'])} residue(s))")
    if report["coldspots"].get("text"):
        lines.append(f"coldspots : {report['coldspots']['text']} "
                     f"({len(report['coldspots']['residues'])} residue(s))")
    if report["geometry"]:
        lines.append("")
        lines.append("geometry of the hotspots on this file:")
        lines += [f"  - {note}" for note in report["geometry"]]
    if report["limitations"]:
        lines.append("")
        lines.append("structural limitations of this target:")
        lines += [f"  - {note}" for note in report["limitations"]]
    return lines


# --------------------------------------------------------------------------- #
# Feature 2: 3D preview
# --------------------------------------------------------------------------- #

CHAIN_PALETTE = ["#3c5b6f", "#B76E79", "#8FA98F", "#C9A227", "#7E6B8F", "#A3785B"]
HOTSPOT_COLOUR = "#D1495B"
COLDSPOT_COLOUR = "#2E86AB"


def preview_target(path, chain: str = "", hotspots="", coldspots="",
                   width: int = 720, height: int = 500):
    """One target structure in py3Dmol, with the selected residues drawn.

    Returns (view, notes). Call `.show()` on the view. `hotspots` and
    `coldspots` may be the raw strings from the form or already-parsed residue
    lists; either way they are drawn only where the residue is actually present
    in the coordinates, and `notes` says what was and was not drawn.

    Interactive clicking: 3Dmol.js can report a click back to the kernel, but in
    classic Jupyter that round trip depends on a widget comm that is exactly what
    Feature 8 exists to stop relying on. So the viewer here is a *display* of a
    selection made from the validated residue list, which cannot select a
    residue that does not exist. `residue_choices` builds that list.
    """
    located = Path(path)
    notes: list[str] = []
    if not located.is_file():
        raise RuntimeError(f"not a file on this machine: {located}")
    kind = hpc.structure_format(located)
    if kind == "fasta":
        raise RuntimeError("a FASTA target has no coordinates to show: BindCraft2 predicts its "
                           "structure during the campaign, so there is nothing to preview here")
    if kind not in ("pdb", "cif"):
        raise RuntimeError(f"{located.name} is not a readable structure file")
    try:
        import py3Dmol
    except ImportError as missing:
        raise RuntimeError(
            "py3Dmol is not importable in this kernel. Install it in the bindcraft2 environment "
            "(python -m pip install py3Dmol), or use the printed validation report and the "
            "residue list, which carry the same information without a browser."
        ) from missing

    inventory = [entry for entry in hpc.chain_inventory(located) if entry.get("polymer")]
    present = {(entry["chain"], number) for entry in inventory
               for start, end in entry["segments"] for number in range(start, end + 1)}

    def resolve(value):
        if isinstance(value, dict):
            return list(value.get("residues") or [])
        if isinstance(value, (list, tuple)):
            return list(value)
        return parse_residue_list(str(value or ""), chain)["residues"]

    wanted = {"hotspot": resolve(hotspots), "coldspot": resolve(coldspots)}

    view = py3Dmol.view(width=width, height=height)
    view.addModel(located.read_text(encoding="utf-8", errors="replace"),
                  "cif" if kind == "cif" else "pdb")
    for index, entry in enumerate(inventory):
        selected = not chain or entry["chain"] == chain
        colour = CHAIN_PALETTE[index % len(CHAIN_PALETTE)] if selected else "#D8D8D8"
        view.setStyle({"chain": entry["chain"]},
                      {"cartoon": {"color": colour, "opacity": 1.0 if selected else 0.45}})
        notes.append(f"chain {entry['chain']}: {entry['residue_count']} residues, "
                     + ("the selected target chain" if selected and chain
                        else "shown faded; not the selected chain" if chain
                        else "no chain selected yet, so all are shown"))

    for label, residues in wanted.items():
        colour = HOTSPOT_COLOUR if label == "hotspot" else COLDSPOT_COLOUR
        drawn = [(letter or chain, number) for letter, number in residues
                 if (letter or chain, number) in present]
        skipped = [f"{letter or chain}{number}" for letter, number in residues
                   if (letter or chain, number) not in present]
        for letter, number in drawn:
            view.addStyle({"chain": letter, "resi": str(number)},
                          {"stick": {"color": colour, "radius": 0.25}})
            view.addStyle({"chain": letter, "resi": str(number)},
                          {"cartoon": {"color": colour}})
        if drawn:
            notes.append(f"{len(drawn)} {label}(s) drawn in {colour}: "
                         + ",".join(f"{letter}{number}" for letter, number in drawn))
        if skipped:
            notes.append(f"{len(skipped)} {label}(s) NOT drawn, because the residue is not in "
                         f"these coordinates: {','.join(skipped[:20])}")
    view.zoomTo()
    view.setBackgroundColor("white")
    return view, notes


# --------------------------------------------------------------------------- #
# Feature 1: importing and saving a prepared target
# --------------------------------------------------------------------------- #

def save_prepared_target(source, chain: str = "", name: str = "", first=None, last=None,
                         hotspots: str = "", coldspots: str = "", source_kind: str = "",
                         provenance: list | None = None) -> dict:
    """Prepare one chain of a structure file and record it in the library.

    The original at `source` is read and never written to. The single-chain
    selection is written under `targets/prepared/`, and a record naming both
    files, both checksums, the chain, the sequence, the numbering and the
    structural metadata goes into the persistent store.

    Returns {"record", "report", "entry", "problems", "duplicate"}:
      * `report` is `hpc.prepare_target`'s own report, unchanged;
      * `entry` is the settings entry for the campaign JSON;
      * `duplicate` is the existing record when this exact selection of this
        exact file was already in the library, in which case the record is
        updated rather than a second one added.

    Nothing about `tested` is touched. A target saved here has not been tested.
    """
    located = Path(source)
    result: dict = {"record": {}, "report": {}, "entry": {}, "problems": [], "duplicate": {}}
    if not located.is_file():
        result["problems"].append(f"not a file on this machine: {located}")
        return result

    source_sha = store_module.checksum(located)
    store = store_module.store()
    kind = hpc.structure_format(located)

    if kind == "fasta":
        result["problems"].append(
            "this is a FASTA file; use save_sequence_target, which records it as a sequence "
            "target rather than pretending it has coordinates")
        return result

    existing = store.target_by_selection(source_sha, chain, first, last)
    if existing:
        result["duplicate"] = existing

    report = hpc.prepare_target(located, chain=chain, name=name, first=first, last=last,
                                output=prepared_root() / f"{_safe(name or located.stem)}.pdb"
                                if name else None,
                                provenance=provenance or [])
    result["report"] = report
    result["problems"] += report["problems"]
    if not report["output"]:
        return result

    # Written under targets/prepared/ whether or not a name was given, so the
    # original and the derived file never share a directory.
    produced = Path(report["output"])
    if produced.parent != prepared_root():
        try:
            prepared_root().mkdir(parents=True, exist_ok=True)
            moved = prepared_root() / produced.name
            produced.replace(moved)
            produced = moved
            report["output"] = str(moved)
        except OSError as failure:
            result["problems"].append(
                f"the target was written to {produced} but could not be moved into "
                f"{prepared_root()}: {failure}. It is usable where it is.")

    validated = validation_report(located, report["chain"], hotspots, coldspots)
    metadata = {"segments": report["segments"], "absent": report["absent"],
                "removed": report["removed"], "chain_note": report.get("chain_note", ""),
                "modifications": validated["modifications"][:50],
                "coordinate_gaps": validated["coordinate_gaps"],
                "hetero": validated["hetero"], "numbering": validated["numbering"],
                "limitations": validated["limitations"],
                "declared_unobserved": {key: value[:200] for key, value
                                        in validated["declared_unobserved"].items()},
                "source_format": kind}
    numbers = [number for start, end in report["segments"] for number in (start, end)]
    record = store.save_target({
        "name": name.strip() or report["name"], "source_kind": source_kind or "cluster path",
        "source_path": str(located), "source_sha256": source_sha,
        "prepared_path": str(produced), "prepared_sha256": store_module.checksum(produced),
        "file_format": "pdb", "chain": report["chain"], "sequence": report["sequence"],
        "residue_first": min(numbers) if numbers else None,
        "residue_last": max(numbers) if numbers else None,
        "residue_count": report["residue_count"],
        "hotspots": validated["hotspots"].get("text", ""),
        "coldspots": validated["coldspots"].get("text", ""),
        "metadata": metadata, "provenance": "\n".join(provenance or []),
        "target_id": store.target_id_for(source_sha, report["chain"], first, last)})
    result["record"] = record
    result["problems"] += record.get("problems", [])
    result["entry"] = settings_entry(record)
    result["validation"] = validated
    return result


def save_sequence_target(name: str, sequence_or_fasta: str, hotspots: str = "",
                         coldspots: str = "", source_kind: str = "pasted sequence") -> dict:
    """Record a pasted or uploaded sequence as a library target.

    A sequence target has no coordinates, so it carries no chain, no numbering
    and no structural metadata, and the record says so instead of leaving those
    fields looking merely empty.
    """
    result: dict = {"record": {}, "report": {}, "entry": {}, "problems": [], "duplicate": {}}
    written = hpc.write_fasta_target(name, sequence_or_fasta, directory=prepared_root())
    result["report"] = written
    result["problems"] += written["problems"]
    if not written["output"]:
        return result
    produced = Path(written["output"])
    digest = store_module.checksum(produced)
    store = store_module.store()
    existing = store.target_by_selection(digest, "", None, None)
    if existing:
        result["duplicate"] = existing
    records = hpc.read_fasta(produced)
    record = store.save_target({
        "name": written["name"], "source_kind": source_kind,
        # A pasted sequence has no earlier original, so the written FASTA is both.
        "source_path": str(produced), "source_sha256": digest,
        "prepared_path": str(produced), "prepared_sha256": digest,
        "file_format": "fasta", "chain": "",
        "sequence": records[0][1] if records else "",
        "residue_count": written.get("residue_count", 0),
        "hotspots": parse_residue_list(hotspots)["text"],
        "coldspots": parse_residue_list(coldspots)["text"],
        "metadata": {"records": [name for name, _ in records],
                     "numbering": "1-based by position in the record; a sequence target has no "
                                  "deposited numbering",
                     "limitations": ["BindCraft2 predicts this target's own structure during the "
                                     "campaign, so hotspots given against it refer to predicted "
                                     "coordinates."]},
        "provenance": f"Recorded by the notebook as a {source_kind}.",
        "target_id": store.target_id_for(digest, "", None, None)})
    result["record"] = record
    result["problems"] += record.get("problems", [])
    result["entry"] = settings_entry(record)
    return result


def save_preset_target(preset: str, hotspots: str = "", coldspots: str = "") -> dict:
    """Record one of the targets BindCraft2 ships as a library target.

    The shipped file is used where it is and never copied or rewritten, so the
    upstream preset stays exactly as upstream wrote it.
    """
    result: dict = {"record": {}, "report": {}, "entry": {}, "problems": [], "duplicate": {}}
    try:
        entry = hpc.preset_target(preset)
    except (OSError, ValueError, KeyError, IndexError) as failure:
        result["problems"].append(f"could not read the shipped preset {preset!r}: {failure}")
        return result
    located = Path(entry["target_path"])
    digest = store_module.checksum(located)
    chain = str(entry.get("chains") or "").split(",")[0].strip()
    store = store_module.store()
    existing = store.target_by_selection(digest, chain, None, None)
    if existing:
        result["duplicate"] = existing
    validated = validation_report(located, chain,
                                 hotspots or str(entry.get("hotspots") or ""),
                                 coldspots or str(entry.get("coldspots") or ""))
    record = store.save_target({
        "name": entry.get("name") or preset, "source_kind": "shipped preset",
        "source_path": str(located), "source_sha256": digest,
        # The preset file is used as it is; there is no derived copy, and saying
        # so is better than pointing prepared_path at a file we did not write.
        "prepared_path": str(located), "prepared_sha256": digest,
        "file_format": hpc.structure_format(located), "chain": chain,
        "sequence": validated["sequence"],
        "residue_count": len(validated["sequence"]),
        "hotspots": validated["hotspots"].get("text", ""),
        "coldspots": validated["coldspots"].get("text", ""),
        "metadata": {"numbering": validated["numbering"],
                     "limitations": validated["limitations"],
                     "preset": preset, "used_in_place": True},
        "provenance": f"Shipped BindCraft2 preset {preset}, used in place and not rewritten.",
        "target_id": store.target_id_for(digest, chain, None, None)})
    result["record"] = record
    result["problems"] += record.get("problems", [])
    result["entry"] = settings_entry(record)
    result["validation"] = validated
    return result


def settings_entry(record: dict) -> dict:
    """The campaign-JSON target entry for one library record.

    Points at the prepared file where there is one and the original otherwise,
    carries the chain only when the target has coordinates, and carries hotspots
    and coldspots only when they were given. This is the shape
    `hpc.build_campaign_settings` already expects, so the campaign JSON written
    from the library is the same JSON the platform has always written.
    """
    entry: dict = {"name": record.get("name") or "target",
                   "target_path": record.get("prepared_path") or record.get("source_path") or ""}
    if record.get("chain"):
        entry["chains"] = record["chain"]
    for key in ("hotspots", "coldspots"):
        if str(record.get(key) or "").strip():
            entry[key] = str(record[key]).strip()
    return entry


def _safe(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text or "")) or "target"


def import_upload(filename: str, content: bytes) -> dict:
    """Store an uploaded file unchanged and describe it.

    {"path", "format", "validation", "problems"}. The bytes land in
    `targets/uploads/` exactly as given - this is the *original*, and
    `save_prepared_target` later derives a single-chain file from it without
    touching it.
    """
    stored = hpc.save_upload(filename, content)
    result = {"path": stored.get("output", ""), "format": "", "validation": {},
              "problems": list(stored["problems"])}
    if not stored.get("output"):
        return result
    result["format"] = hpc.structure_format(stored["output"])
    result["validation"] = validation_report(stored["output"])
    return result


def refresh_library() -> dict:
    """What the Refresh Target Library button does: re-sweep and re-count."""
    found = library_options(refresh=True)
    return found


def library_table(search: str = "") -> tuple:
    """(columns, rows) of the prepared library, for a table in the notebook."""
    columns = ["name", "chain", "residues", "format", "used by a campaign", "source file",
               "prepared file", "source sha256", "updated"]
    rows = []
    for record in store_module.store().targets(search):
        metadata = {}
        try:
            metadata = json.loads(record.get("metadata_json") or "{}")
        except ValueError:
            metadata = {}
        rows.append({
            "name": record["name"], "chain": record.get("chain") or "(sequence target)",
            "residues": record.get("residue_count", 0),
            "format": record.get("file_format") or "",
            "used by a campaign": (record.get("tested_note") or "yes") if record.get("tested")
                                  else "no - never used",
            "source file": record.get("source_path", ""),
            "prepared file": record.get("prepared_path", ""),
            "source sha256": (record.get("source_sha256") or "")[:16],
            "updated": record.get("updated_at", ""),
            "_metadata": metadata})
    return columns, rows
