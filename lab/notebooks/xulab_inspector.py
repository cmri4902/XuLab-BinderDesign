"""Xu Lab BindCraft2 - the Binder Inspector, campaign rediscovery and the review package.

Features 4 (rediscovery half), 5 (Binder Inspector) and 7 (experimental review
package).

The three questions this module exists to answer
------------------------------------------------
  1. *Where does the predicted binder bind on the target protein?*
     `candidate_record()["binding"]` - the contacted residues on the target,
     each one checked against the target file's own coordinates before it is
     reported, with its position in the target sequence and whether it is one of
     the hotspots the campaign was steered at.
  2. *What amino acid sequences should researchers evaluate experimentally?*
     `candidate_record()["sequences"]` - the model's own output sequence, split
     into VH and VL where the scaffold framework proves which is which, with the
     CDR loops annotated, and an explicit statement of what a construct would
     still need that the model did not design.
  3. *What does the predicted complex look like?*
     `show_candidate()` - the design's own `.cif`, with the target, the binder
     chains, the epitope, the paratope and the CDR loops drawn separately.

What is a prediction and what is not
------------------------------------
Everything in here is read out of the pipeline's own output files. No sequence,
residue or metric is synthesised, and no candidate is invented to fill a list.
A contacted residue is a residue of a *predicted* complex: it is not a mapped
epitope and it is not evidence of binding. Every report this module produces
carries that statement, because a table of interface residues read without it is
exactly the thing a reader will mistake for experimental data.

Nothing here writes into a campaign
-----------------------------------
The ranking CSV, the refolded CSV, the trajectory CSV and the `.cif` files are
opened read-only and never rewritten. Reviews, notes and shortlists go to the
separate store; exports go to a new folder under `results/exports/`.
"""

from __future__ import annotations

import csv
import html
import json
import re
import shutil
import zipfile
from pathlib import Path

import xulab_hpc as hpc
import xulab_library as library
import xulab_store as store_module

# What a model-derived sequence is not. Printed with every sequence the platform
# hands a researcher, because the gap between "the designed binder" and
# "something you can express" is where a wet-lab week gets lost.
CONSTRUCT_NOTE = (
    "This is the sequence the model designed, and nothing else. It does NOT include: a signal "
    "peptide or secretion leader; an expression or purification tag (His, FLAG, Strep, Fc); an "
    "scFv VH-VL linker unless the designed chains are already written as one chain; a protease "
    "site; codon optimisation; or any vector sequence. For a multi-chain design the chains are "
    "given separately exactly as the model produced them - joining them into a single-chain "
    "construct is a construct-design decision this platform does not make for you."
)

PREDICTION_NOTE = (
    "Every residue, contact and score here is read from a structure the pipeline PREDICTED. "
    "i_pDAE, i_pTM, i_pAE, pLDDT and pTM are prediction confidence: they are not affinity, not "
    "specificity, not stability and not a probability of binding. A contacted residue is a "
    "contact in a predicted model, not a mapped epitope and not experimental evidence that this "
    "binder binds."
)


# --------------------------------------------------------------------------- #
# Feature 4: rediscovering campaigns that already exist on disk
# --------------------------------------------------------------------------- #

def _modality_of(campaign: hpc.Campaign, settings: dict) -> str:
    declared = settings.get("modality")
    if isinstance(declared, list):
        return ",".join(str(part) for part in declared)
    if declared:
        return str(declared)
    for row in (campaign.ranked[:1] + campaign.candidates[:1]):
        if row.get("settings_modality"):
            return str(row["settings_modality"])
    return ""


def _recorded_settings(campaign: hpc.Campaign) -> dict:
    metadata = campaign.metadata or {}
    settings = metadata.get("settings")
    return settings if isinstance(settings, dict) else {}


def register_campaign(folder, discovered: bool = True, extra: dict | None = None) -> dict:
    """Record a campaign folder in the persistent memory, without touching it.

    Reads the campaign's own `campaign_metadata.json` and output CSVs to fill in
    the target, modality, configuration snapshot, counts and candidate index.
    Called for a folder found on disk (`discovered=True`) and also right after a
    submission (`discovered=False`, with the submission's own facts in `extra`).

    A folder already in the memory is *updated*, keyed on its results directory,
    so sweeping the results root repeatedly cannot create rival records and
    cannot lose a review: reviews are keyed on the campaign id, which a re-sweep
    preserves.
    """
    folder = Path(folder)
    result = {"campaign": {}, "problems": [], "candidates": 0}
    try:
        campaign = hpc.load_campaign(folder)
    except FileNotFoundError as failure:
        result["problems"].append(str(failure))
        return result

    settings = _recorded_settings(campaign)
    targets = settings.get("targets") if isinstance(settings.get("targets"), list) else []
    first_target = targets[0] if targets else {}
    target_path = str(first_target.get("target_path") or "")

    record = {
        "name": str(settings.get("campaign_name") or folder.name),
        "target_name": str(first_target.get("name") or ""),
        "target_path": target_path,
        "target_sha256": store_module.checksum(target_path) if target_path else "",
        "modality": _modality_of(campaign, settings),
        "config": settings or (campaign.metadata or {}),
        "trajectories": len(campaign.attempts),
        "accepted": len(campaign.ranked),
        "rejected": sum(1 for row in campaign.candidates
                        if (row.get("failed_filters") or "").strip()),
        "results_dir": str(folder),
        "project_root": str(hpc.PROJECT_ROOT),
        "source_tree": str(hpc.SOURCE_TREE),
        "discovered": 1 if discovered else 0,
        "status": "found on disk" if discovered else "submitted",
    }
    record.update(extra or {})

    store = store_module.store()
    stored = store.save_campaign(record)
    result["campaign"] = stored
    result["problems"] += stored.get("problems", [])

    index = []
    for row in campaign.ranked:
        design = (row.get("design") or "").strip()
        if not design:
            continue
        files = [path for path in campaign.structures
                 if path.stem == design or path.stem.startswith(design + "_")]
        index.append({"design": design, "rank": str(row.get("rank") or ""), "accepted": True,
                      "structure_path": str(files[0]) if files else "",
                      "sequence": str(row.get("Binder_Sequence") or "")})
    failure = store.save_candidates(stored.get("campaign_id", ""), index)
    if failure:
        result["problems"].append(failure)
    result["candidates"] = len(index)
    return result


def rediscover_campaigns(root=None) -> dict:
    """Register every campaign folder under the results root.

    This is what makes a historical campaign - the PD-L1 results among them -
    readable after a kernel restart or a fresh checkout, without rerunning
    anything. Folders are read and recorded; not one byte in them is written.
    """
    folders = hpc.campaign_folders(root)
    summary = {"folders": len(folders), "registered": [], "problems": []}
    for folder in folders:
        outcome = register_campaign(folder, discovered=True)
        summary["problems"] += [f"{folder.name}: {problem}" for problem in outcome["problems"]]
        if outcome["campaign"]:
            summary["registered"].append({
                "name": outcome["campaign"].get("name", folder.name),
                "campaign_id": outcome["campaign"].get("campaign_id", ""),
                "accepted": outcome["campaign"].get("accepted", 0),
                "candidates": outcome["candidates"],
                "new": not outcome["campaign"].get("replaced"),
                "results_dir": str(folder)})
    return summary


def sync_job_statuses(limit: int = 50) -> dict:
    """Refresh the recorded status of every campaign that has a SLURM job id.

    Uses the helper layer's existing `job_status`, which asks squeue and then
    sacct. A kernel that can reach neither leaves the recorded status alone
    rather than overwriting it with "UNKNOWN": a status that was true yesterday
    beats one that is false today.
    """
    store = store_module.store()
    summary = {"checked": 0, "updated": [], "problems": []}
    for record in store.campaigns()[:limit]:
        job = (record.get("slurm_job_id") or "").strip()
        if not job:
            continue
        summary["checked"] += 1
        status = hpc.job_status(job)
        state = status.get("state", "")
        if not state or state == "UNKNOWN":
            continue
        final = state if state in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                                   "OUT_OF_MEMORY", "NODE_FAIL") else ""
        counts = {}
        folder = Path(record.get("results_dir") or "")
        if folder.is_dir():
            try:
                reloaded = hpc.load_campaign(folder)
                counts = {"trajectories": len(reloaded.attempts),
                          "accepted": len(reloaded.ranked),
                          "rejected": sum(1 for row in reloaded.candidates
                                          if (row.get("failed_filters") or "").strip())}
            except FileNotFoundError:
                counts = {}
        failure = store.update_campaign_status(record["campaign_id"], state, final, counts)
        if failure:
            summary["problems"].append(failure)
        else:
            summary["updated"].append({"name": record.get("name", ""), "job": job,
                                       "state": state, **counts})
    return summary


HISTORY_COLUMNS = ["campaign", "modality", "target", "job", "status", "trajectories",
                   "accepted", "shortlisted", "submitted", "deployment", "commit",
                   "results directory"]


def campaign_history(search: str = "", deployment: str = "") -> tuple:
    """(columns, rows) of the persistent campaign history, newest first."""
    store = store_module.store()
    rows = []
    for record in store.campaigns(search, deployment):
        shortlisted = len(store.shortlist(record["campaign_id"]))
        rows.append({
            "campaign": record.get("name", ""),
            "modality": record.get("modality", ""),
            "target": record.get("target_name") or Path(record.get("target_path") or "").name,
            "job": record.get("slurm_job_id") or "",
            "status": record.get("final_status") or record.get("status") or "",
            "trajectories": record.get("trajectories", 0),
            "accepted": record.get("accepted", 0),
            "shortlisted": shortlisted,
            "submitted": (record.get("submitted_at") or record.get("created_at") or "")[:19],
            "deployment": record.get("deployment", ""),
            "commit": (record.get("git_commit") or "")[:12],
            "results directory": record.get("results_dir", ""),
            "_campaign_id": record["campaign_id"]})
    return HISTORY_COLUMNS, rows


# --------------------------------------------------------------------------- #
# Feature 5B: where the binder binds
# --------------------------------------------------------------------------- #

_RESIDUE_LABEL = re.compile(r"^([A-Z])(-?\d+)([A-Za-z]?)$")


def target_residue_map(target_path, chain: str = "") -> dict:
    """{(chain, number): one-letter code} for a target file, or {} if unreadable.

    The authority a contacted-residue label is checked against. Built from the
    target file the campaign itself recorded, in that file's own author
    numbering - the numbering the hotspots were given in and the numbering
    BindCraft2 wrote into its output.
    """
    located = Path(str(target_path or ""))
    if not located.is_file():
        return {}
    mapping: dict = {}
    for entry in hpc.chain_inventory(located):
        if not entry.get("polymer") or (chain and entry["chain"] != chain):
            continue
        numbers = [number for start, end in entry["segments"] for number in range(start, end + 1)]
        for index, number in enumerate(numbers):
            if index < len(entry["sequence"]):
                mapping[(entry["chain"], number)] = entry["sequence"][index]
    return mapping


def map_target_contacts(labels: str, target_path, chain: str = "",
                        hotspots: str = "") -> dict:
    """Interface residues on the target, checked against the target's coordinates.

    `labels` is BindCraft2's `Interface_Target_Residues`, written as `D162,K220`.
    Each label is confirmed against the target file: the residue at that number
    must be the residue the label names. A label that does not match is reported
    as unverified with the reason, never silently placed on the structure, since
    an off-by-one in an epitope report is worse than no report.

    Returns {"contacts", "unverified", "hotspots", "covered", "missed",
    "coverage_note", "sequence_positions", "note"}. `sequence_positions` gives
    each contact's 1-based index into the target chain's present sequence, which
    is what Feature 5B's "mapping of interface residues to amino acid sequence"
    asks for.
    """
    mapping = target_residue_map(target_path, chain)
    present_chains = sorted({key[0] for key in mapping})
    default_chain = chain or (present_chains[0] if len(present_chains) == 1 else "")
    ordered = sorted({key for key in mapping}, key=lambda key: (key[0], key[1]))
    position_of = {key: index + 1 for index, key in enumerate(ordered)}

    result: dict = {"contacts": [], "unverified": [], "hotspots": [], "covered": [],
                    "missed": [], "coverage_note": "", "sequence_positions": [], "note": ""}
    if not mapping:
        result["note"] = (
            "The campaign's target file could not be read from here, so the contacted residues "
            "below are reported exactly as the pipeline wrote them and could not be checked "
            "against the target's own coordinates or placed in its sequence.")
        for label in [part.strip() for part in str(labels or "").split(",") if part.strip()]:
            result["contacts"].append({"label": label, "chain": default_chain, "number": None,
                                       "code": "", "sequence_position": None,
                                       "verified": False})
        return result

    for raw in [part.strip() for part in str(labels or "").split(",") if part.strip()]:
        match = _RESIDUE_LABEL.match(raw.upper())
        if not match:
            result["unverified"].append({"label": raw,
                                         "reason": "not in the form <residue letter><number>"})
            continue
        code, number = match.group(1), int(match.group(2))
        candidates = ([(default_chain, number)] if default_chain
                      else [(letter, number) for letter in present_chains])
        for key in candidates:
            if mapping.get(key) == code:
                result["contacts"].append({
                    "label": raw, "chain": key[0], "number": number, "code": code,
                    "sequence_position": position_of.get(key), "verified": True})
                break
        else:
            found = {mapping.get((letter, number)) for letter in present_chains}
            found.discard(None)
            result["unverified"].append({
                "label": raw,
                "reason": (f"the target file has {'/'.join(sorted(found))} at residue {number}, "
                           f"not {code}" if found else
                           f"residue {number} is not present in the target file's coordinates")})

    result["sequence_positions"] = [
        f"{item['code']}{item['number']} (position {item['sequence_position']} of the "
        f"{len(ordered)} residues present in chain {item['chain']})"
        for item in result["contacts"] if item["sequence_position"]]

    parsed = library.parse_residue_list(hotspots, default_chain)
    wanted = {(letter or default_chain, number) for letter, number in parsed["residues"]}
    result["hotspots"] = [f"{letter}{number}" for letter, number in sorted(wanted)]
    if wanted:
        contacted = {(item["chain"], item["number"]) for item in result["contacts"]}
        result["covered"] = [f"{mapping.get(key, '')}{key[1]}" for key in sorted(wanted & contacted)]
        result["missed"] = [f"{mapping.get(key, '')}{key[1]}" for key in sorted(wanted - contacted)]
        result["coverage_note"] = (
            f"{len(result['covered'])} of {len(wanted)} requested hotspot residue(s) are "
            f"contacted in this predicted complex"
            + (f"; not contacted: {', '.join(result['missed'])}" if result["missed"] else "")
            + ". Hotspot coverage is a property of the prediction, not a measured epitope.")
    else:
        result["coverage_note"] = ("No hotspots were requested for this campaign, so there is no "
                                   "coverage to report: BindCraft2 chose the interface itself.")
    return result


# --------------------------------------------------------------------------- #
# Feature 5: one candidate, completely
# --------------------------------------------------------------------------- #

def campaign_hotspots(campaign: hpc.Campaign) -> tuple:
    """(hotspots, coldspots, target_path, target_chain, target_name) as recorded."""
    settings = _recorded_settings(campaign)
    targets = settings.get("targets") if isinstance(settings.get("targets"), list) else []
    first = targets[0] if targets else {}
    return (str(first.get("hotspots") or ""), str(first.get("coldspots") or ""),
            str(first.get("target_path") or ""),
            str(first.get("chains") or "").split(",")[0].strip(),
            str(first.get("name") or ""))


def candidate_records(campaign: hpc.Campaign, limit: int = 10, modality: str = "",
                      campaign_id: str = "") -> list[dict]:
    """Every accepted candidate of a campaign, as the Inspector's own records.

    Built on `hpc.top_designs`, so the VH/VL identification, loop annotation and
    paratope splitting are the proven ones, with the target-side interface
    mapping, the review state and the construct caveats added. The order is the
    pipeline's own ranking; the list is never padded to `limit`.
    """
    report = hpc.top_designs(campaign, limit=limit, modality=modality)
    hotspots, coldspots, target_path, target_chain, target_name = campaign_hotspots(campaign)
    store = store_module.store()
    structures = {path.stem: path for path in campaign.structures}
    records = []
    for entry in report["designs"]:
        design = entry["design"]
        row = next((item for item in campaign.ranked
                    if (item.get("design") or "").strip() == design), {})
        binding = map_target_contacts(entry["target_residues"], target_path, target_chain,
                                      hotspots)
        review = store.review(campaign_id, design) if campaign_id else {
            "status": store_module.DEFAULT_REVIEW_STATE, "notes": "", "reviewer": ""}
        records.append({
            # A. identity
            "identity": {
                "campaign": campaign.folder.name,
                "campaign_id": campaign_id,
                "rank": entry["rank"],
                "design": design,
                "modality": report["modality"] or _modality_of(campaign,
                                                               _recorded_settings(campaign)),
                "accepted": True,
                "acceptance_note": ("This design passed every acceptance filter the campaign was "
                                    "configured with. Acceptance is a computational outcome, not "
                                    "evidence of binding."),
                "structure": entry["structure"],
                "structure_path": entry["structure_path"],
            },
            # B. where it binds
            "binding": {
                "target_name": target_name or Path(target_path).stem or "(not recorded)",
                "target_path": target_path,
                "target_chain": target_chain or "(not recorded)",
                "target_contacts": binding["contacts"],
                "target_unverified": binding["unverified"],
                "sequence_positions": binding["sequence_positions"],
                "hotspots_requested": binding["hotspots"],
                "hotspots_covered": binding["covered"],
                "hotspots_missed": binding["missed"],
                "coverage_note": binding["coverage_note"],
                "target_note": binding["note"],
                "binder_contacts": _binder_contacts(entry),
                "confidence": entry["confidence"],
                "interface": entry["interface"],
            },
            # C. what to order
            "sequences": {
                "full": str(row.get("Binder_Sequence") or ""),
                "chains": [chain.strip() for chain in
                           str(row.get("Binder_Sequence") or "").split("/") if chain.strip()],
                "domains": entry["domains"],
                "hcdr3": entry.get("hcdr3") or {},
                "construct_note": CONSTRUCT_NOTE,
            },
            # the researcher's own verdict
            "review": {"status": review.get("status", store_module.DEFAULT_REVIEW_STATE),
                       "notes": review.get("notes", ""),
                       "reviewer": review.get("reviewer", ""),
                       "updated_at": review.get("updated_at", "")},
            "_row": row,
            "_structures": structures,
        })
    return records


def _binder_contacts(entry: dict) -> list[dict]:
    """The paratope, per designed domain, with each loop it falls in named."""
    found = []
    for domain in entry.get("domains", []):
        paratope = domain.get("paratope") or {}
        found.append({
            "domain": domain.get("domain", ""),
            "chain_position": domain.get("chain_position"),
            "in_loops": {name: list(labels) for name, labels
                         in (paratope.get("loops") or {}).items()},
            "framework": list(paratope.get("framework") or []),
            "unmapped": list(paratope.get("unmapped") or []),
            "contacts": paratope.get("contacts", 0)})
    return found


def candidate_lines(record: dict) -> list[str]:
    """One candidate rendered as the lines the Inspector prints.

    Kept out of the notebook so the wording - especially every caveat - is
    reviewable and testable rather than retyped in a cell.
    """
    identity, binding, sequences = record["identity"], record["binding"], record["sequences"]
    lines = ["=" * 86,
             f"A. CANDIDATE  rank {identity['rank']}   {identity['design']}",
             "=" * 86,
             f"  campaign        : {identity['campaign']}",
             f"  binder modality : {identity['modality'] or '(not recorded)'}",
             f"  candidate id    : {identity['design']}",
             f"  acceptance      : ACCEPTED - {identity['acceptance_note']}",
             f"  structure file  : {identity['structure'] or '(no complex file found)'}",
             f"  review state    : {record['review']['status']}"
             + (f"   ({record['review']['updated_at'][:19]})"
                if record['review']['updated_at'] else "")]
    if record["review"]["notes"]:
        lines.append(f"  review notes    : {record['review']['notes']}")

    lines += ["", "B. WHERE IT BINDS ON THE TARGET",
              f"  target protein  : {binding['target_name']}",
              f"  target chain    : {binding['target_chain']}",
              f"  target file     : {binding['target_path'] or '(not recorded)'}"]
    if binding["target_note"]:
        lines.append(f"  note            : {binding['target_note']}")
    verified = [item["label"] for item in binding["target_contacts"] if item["verified"]]
    lines.append(f"  contacted target residues ({len(verified)} confirmed against the target "
                 f"file): {', '.join(verified) or '(none recorded)'}")
    for item in binding["target_unverified"]:
        lines.append(f"    NOT CONFIRMED  {item['label']}: {item['reason']}")
    if binding["sequence_positions"]:
        lines.append("  mapped into the target sequence:")
        for text in binding["sequence_positions"]:
            lines.append(f"    {text}")
    lines.append(f"  hotspots requested : {', '.join(binding['hotspots_requested']) or 'none'}")
    if binding["hotspots_requested"]:
        lines.append(f"  hotspots contacted : {', '.join(binding['hotspots_covered']) or 'none'}")
    lines.append(f"  coverage        : {binding['coverage_note']}")
    lines.append("  paratope - the contacted residues on the binder:")
    for domain in binding["binder_contacts"]:
        label = domain["domain"] or f"chain {domain['chain_position']}"
        lines.append(f"    {label}: {domain['contacts']} contact(s)")
        for name, labels in domain["in_loops"].items():
            lines.append(f"      {name:<8} {', '.join(labels)}")
        if domain["framework"]:
            lines.append(f"      framework {', '.join(domain['framework'])}")
        if domain["unmapped"]:
            lines.append(f"      NOT PLACED {', '.join(domain['unmapped'])} "
                         "(the label did not match this design's sequence at that position)")
    if binding["confidence"]:
        lines.append("  confidence      : "
                     + "  ".join(f"{key}={value}" for key, value in binding["confidence"].items()))
    for key, value in binding["interface"].items():
        lines.append(f"  {key:<32}{value}")

    lines += ["", "C. SEQUENCES TO EVALUATE EXPERIMENTALLY"]
    for domain in sequences["domains"]:
        name = domain.get("domain", "?")
        lines.append(f"  {name}  ({domain.get('length', 0)} aa, output chain "
                     f"{domain.get('chain_position', '?')})")
        if domain.get("anchors_matched"):
            lines.append(f"    identified by : {domain['anchors_matched']}")
        lines.append(f"    sequence      : {domain.get('sequence') or '(unavailable)'}")
        for note in domain.get("notes", []):
            lines.append(f"    note          : {note}")
        for loop in domain.get("loops", []):
            if loop.get("sequence") is None:
                lines.append(f"    {loop['name']:<8} {loop['scaffold_span']:<10} "
                             f"unavailable: {loop['unavailable']}")
                continue
            lines.append(f"    {loop['name']:<8} {loop['scaffold_span']:<10} {loop['sequence']}"
                         f"  ({loop['length']} aa)")
    hcdr3 = sequences.get("hcdr3") or {}
    if hcdr3:
        if hcdr3.get("sequence"):
            lines.append(f"  HCDR3 (Kabat)   : {hcdr3['sequence']}  ({hcdr3['length']} aa, "
                         f"stem {hcdr3.get('stem')} .. motif {hcdr3.get('motif')})")
        else:
            lines.append(f"  HCDR3 (Kabat)   : unavailable: {hcdr3.get('unavailable', '')}")
    lines.append("")
    lines.append("  WHAT THIS SEQUENCE IS NOT:")
    for piece in _wrap(sequences["construct_note"], 82):
        lines.append(f"    {piece}")
    lines.append("")
    for piece in _wrap(PREDICTION_NOTE, 82):
        lines.append(f"  {piece}")
    return lines


def _wrap(text: str, width: int) -> list[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


def candidate_fasta(record: dict) -> str:
    """FASTA for one candidate, with the domain names the annotation established.

    Headers carry the rank and the confidence readings so a file pulled out of a
    chat thread three weeks later still says what it is. The construct caveat is
    not written into a FASTA header, because a header is not where a researcher
    will read it - `review_package` writes it as its own file.
    """
    identity, sequences = record["identity"], record["sequences"]
    notes = " ".join(f"{key}={value}" for key, value
                     in list(record["binding"]["confidence"].items())[:4])
    records = []
    for domain in sequences["domains"]:
        sequence = domain.get("sequence") or ""
        if not sequence:
            continue
        label = domain.get("domain", "")
        suffix = label if label in ("VH", "VL") else f"chain{domain.get('chain_position', 1)}"
        records.append(f">{identity['design']}_{suffix} rank={identity['rank']} "
                       f"modality={identity['modality']} {notes}".rstrip()
                       + "\n" + sequence)
    if not records and sequences["chains"]:
        for number, sequence in enumerate(sequences["chains"], start=1):
            records.append(f">{identity['design']}_chain{number} rank={identity['rank']} "
                           f"{notes}".rstrip() + "\n" + sequence)
    return "\n".join(records) + ("\n" if records else "")


# --------------------------------------------------------------------------- #
# Feature 5D: the interactive 3D structure
# --------------------------------------------------------------------------- #

EPITOPE_COLOUR = "#D1495B"
PARATOPE_COLOUR = "#C9A227"
CDR_COLOURS = {"HCDR1": "#E07A5F", "HCDR2": "#F2CC8F", "HCDR3": "#D1495B",
               "LCDR1": "#81B29A", "LCDR2": "#3D5A80", "LCDR3": "#8E7DBE"}
TARGET_COLOUR = "#5C6B73"
BINDER_COLOURS = ["#3c5b6f", "#B76E79", "#8FA98F", "#C9A227"]


def show_candidate(campaign: hpc.Campaign, record: dict, colour_by: str = "chain",
                   highlight=("epitope",), width: int = 760, height: int = 560):
    """One accepted complex in py3Dmol, with the target and binder distinguished.

    `highlight` is any combination of "epitope" (the contacted target residues),
    "paratope" (the contacted binder residues) and "CDRs" (the annotated loops,
    one colour each). Every highlight is drawn only where this code can place it
    from the recorded output: a residue label that did not check out against the
    structure is reported in the returned notes and not drawn, rather than drawn
    at a guessed position.

    Returns (view, notes). Call `.show()` on the view.
    """
    path = Path(record["identity"]["structure_path"] or "")
    if not path.is_file():
        raise RuntimeError(
            f"no complex file on disk for {record['identity']['design']}. The ranking lists it, "
            f"so the file is missing or elsewhere: looked in {campaign.folder / '3_Ranked'}.")
    try:
        import py3Dmol
    except ImportError as missing:
        raise RuntimeError(
            "py3Dmol is not importable in this kernel. Install it in the bindcraft2 environment "
            "(python -m pip install py3Dmol), or export the .cif files and open them in PyMOL or "
            "ChimeraX - the Inspector's tables carry the same residue numbers."
        ) from missing

    modality = record["identity"]["modality"]
    reference = {}
    if modality:
        for name in re.split(r"[,;]", modality):
            try:
                reference = hpc.scaffold_reference(name.strip())
                break
            except RuntimeError:
                continue
    chains = hpc.structure_domains(path, reference or None,
                                   hpc.campaign_target_sequences(campaign) or None)
    residues = hpc.cif_chain_residues(path)
    notes: list[str] = []

    view = py3Dmol.view(width=width, height=height)
    view.addModel(path.read_text(encoding="utf-8", errors="replace"), "cif")
    if colour_by == "pLDDT":
        view.setStyle({}, {"cartoon": {"colorscheme": {"prop": "b", "gradient": "roygb",
                                                       "min": 50, "max": 90}}})
        notes.append("coloured by per-residue pLDDT (0-100, from the B-factor column): red is "
                     "low confidence, blue is high")
    else:
        binder_index = 0
        for entry in chains:
            if entry["domain"].startswith("target"):
                colour = TARGET_COLOUR
            else:
                colour = BINDER_COLOURS[binder_index % len(BINDER_COLOURS)]
                binder_index += 1
            view.setStyle({"chain": entry["chain"]}, {"cartoon": {"color": colour}})
            notes.append(f"chain {entry['chain']}  {entry['length']:>4} residues  "
                         f"{entry['domain']}  [{colour}]  ({entry['evidence']})")

    wanted = {name.lower() for name in (highlight or ())}
    target_chains = [entry["chain"] for entry in chains if entry["domain"].startswith("target")]
    binder_chains = [entry["chain"] for entry in chains
                     if not entry["domain"].startswith("target")]

    if "epitope" in wanted:
        notes += _draw_labels(view, record["binding"]["target_contacts"], target_chains,
                              residues, EPITOPE_COLOUR, "epitope (contacted target residue)",
                              from_mapped=True)
        for item in record["binding"]["target_unverified"]:
            notes.append(f"epitope NOT drawn for {item['label']}: {item['reason']}")

    if "paratope" in wanted:
        for position, domain in enumerate(record["binding"]["binder_contacts"]):
            labels = [{"label": label} for group in domain["in_loops"].values() for label in group]
            labels += [{"label": label} for label in domain["framework"]]
            chain = (binder_chains[position] if position < len(binder_chains) else "")
            notes += _draw_labels(view, labels, [chain] if chain else binder_chains, residues,
                                  PARATOPE_COLOUR,
                                  f"paratope on {domain['domain'] or 'a binder chain'}")
            if domain["unmapped"]:
                notes.append(f"paratope NOT drawn for {', '.join(domain['unmapped'])}: the label "
                             "did not match the design's own sequence at that position")

    if "cdrs" in wanted:
        notes += _draw_loops(view, record, binder_chains, residues)

    view.zoomTo()
    view.setBackgroundColor("white")
    return view, notes


def _draw_labels(view, labels: list, candidate_chains: list, residues: dict, colour: str,
                 what: str, from_mapped: bool = False) -> list[str]:
    """Draw sticks on residues named as `<code><number>`, where they check out.

    A label is placed on a chain only when that chain carries that residue code
    at that number in the complex file. Nothing is drawn by elimination.
    """
    drawn, skipped = [], []
    for item in labels:
        label = str(item.get("label") or "")
        match = _RESIDUE_LABEL.match(label.upper())
        if not match:
            skipped.append(label)
            continue
        code, number = match.group(1), int(match.group(2))
        placed = False
        for chain in candidate_chains:
            found = dict(residues.get(chain, []))
            if found.get(number) == code:
                view.addStyle({"chain": chain, "resi": str(number)},
                              {"stick": {"color": colour, "radius": 0.3}})
                drawn.append(f"{chain}:{code}{number}")
                placed = True
                break
        if not placed:
            skipped.append(label)
    notes = []
    if drawn:
        notes.append(f"{len(drawn)} {what} residue(s) drawn in {colour}: {', '.join(drawn)}")
    if skipped and not from_mapped:
        notes.append(f"{len(skipped)} {what} label(s) not drawn, because no chain of this "
                     f"complex carries that residue at that number: {', '.join(skipped)}")
    return notes


def _draw_loops(view, record: dict, binder_chains: list, residues: dict) -> list[str]:
    """Colour each annotated CDR loop on the binder chain it belongs to.

    The loop's span is a position range in the *designed domain sequence*, so it
    is placed by matching the loop's own sequence inside the chain's sequence in
    the complex file. A loop whose sequence is not found exactly once in that
    chain is not drawn, because colouring the wrong six residues would be worse
    than colouring none.
    """
    notes = []
    for position, domain in enumerate(record["sequences"]["domains"]):
        chain = binder_chains[position] if position < len(binder_chains) else ""
        if not chain:
            continue
        numbered = residues.get(chain, [])
        chain_sequence = "".join(code for _, code in numbered)
        numbers = [number for number, _ in numbered]
        for loop in domain.get("loops", []):
            sequence = loop.get("sequence")
            if not sequence:
                notes.append(f"{loop['name']} not drawn: {loop.get('unavailable') or 'unavailable'}")
                continue
            if chain_sequence.count(sequence) != 1:
                notes.append(f"{loop['name']} ({sequence}) not drawn: it occurs "
                             f"{chain_sequence.count(sequence)}x in chain {chain}, so its "
                             "position is not unambiguous")
                continue
            start = chain_sequence.find(sequence)
            span = numbers[start:start + len(sequence)]
            colour = CDR_COLOURS.get(loop["name"], "#888888")
            view.addStyle({"chain": chain, "resi": [str(number) for number in span]},
                          {"stick": {"color": colour, "radius": 0.3}})
            view.setStyle({"chain": chain, "resi": [str(number) for number in span]},
                          {"cartoon": {"color": colour}})
            notes.append(f"{loop['name']} drawn on chain {chain} residues "
                         f"{span[0]}-{span[-1]} in {colour}: {sequence}")
    return notes


def compare_candidates(campaign: hpc.Campaign, records: list, colour_by: str = "chain",
                       width: int = 460, height: int = 380):
    """A grid of up to ten accepted complexes, target and binder distinguished.

    The Compare View the notebook has always had, built from Inspector records
    so the chain colouring agrees with the individual view.
    """
    shown = [record for record in records
             if Path(record["identity"]["structure_path"] or "").is_file()][:10]
    if not shown:
        raise RuntimeError(f"no accepted complex files to compare in "
                           f"{campaign.folder / '3_Ranked'}")
    try:
        import py3Dmol
    except ImportError as missing:
        raise RuntimeError(
            "py3Dmol is not importable in this kernel. Install it in the bindcraft2 environment "
            "(python -m pip install py3Dmol) or export the .cif files."
        ) from missing

    columns = min(2, len(shown))
    rows = -(-len(shown) // columns)
    view = py3Dmol.view(viewergrid=(rows, columns), width=width * columns, height=height * rows)
    targets = hpc.campaign_target_sequences(campaign) or None
    notes = []
    for index, record in enumerate(shown):
        where = (index // columns, index % columns)
        path = Path(record["identity"]["structure_path"])
        view.addModel(path.read_text(encoding="utf-8", errors="replace"), "cif", viewer=where)
        if colour_by == "pLDDT":
            view.setStyle({}, {"cartoon": {"colorscheme": {"prop": "b", "gradient": "roygb",
                                                           "min": 50, "max": 90}}}, viewer=where)
        else:
            labelled = hpc.structure_domains(path, None, targets)
            binder_index = 0
            for entry in labelled:
                if entry["domain"].startswith("target"):
                    colour = TARGET_COLOUR
                else:
                    colour = BINDER_COLOURS[binder_index % len(BINDER_COLOURS)]
                    binder_index += 1
                view.setStyle({"chain": entry["chain"]}, {"cartoon": {"color": colour}},
                              viewer=where)
        view.zoomTo(viewer=where)
        notes.append(f"{index + 1}. rank {record['identity']['rank']} "
                     f"{record['identity']['design']}  ({path.name})")
    view.setBackgroundColor("white")
    return view, notes


# --------------------------------------------------------------------------- #
# Feature 7: the experimental review package
# --------------------------------------------------------------------------- #

SUMMARY_COLUMNS = ["rank", "design", "modality", "review_status", "review_notes",
                   "target", "target_chain", "contacted_target_residues",
                   "hotspots_requested", "hotspots_contacted", "paratope",
                   "VH_sequence", "VL_sequence", "HCDR3_Kabat", "binder_sequence",
                   "i_pDAE", "i_pTM", "i_pAE", "pLDDT", "Interface_Residues",
                   "Interface_BuriedArea", "structure_file"]


def summary_rows(records: list) -> list[dict]:
    """One row per candidate, flattened for a CSV and for the HTML report."""
    rows = []
    for record in records:
        identity, binding, sequences = record["identity"], record["binding"], record["sequences"]
        domains = {domain.get("domain"): domain.get("sequence") or ""
                   for domain in sequences["domains"]}
        hcdr3 = sequences.get("hcdr3") or {}
        paratope = "; ".join(
            f"{domain['domain'] or 'chain'}: "
            + ",".join([label for group in domain["in_loops"].values() for label in group]
                       + domain["framework"])
            for domain in binding["binder_contacts"] if domain["contacts"])
        rows.append({
            "rank": identity["rank"], "design": identity["design"],
            "modality": identity["modality"],
            "review_status": record["review"]["status"],
            "review_notes": record["review"]["notes"],
            "target": binding["target_name"], "target_chain": binding["target_chain"],
            "contacted_target_residues": ",".join(item["label"] for item
                                                  in binding["target_contacts"]
                                                  if item["verified"]),
            "hotspots_requested": ",".join(binding["hotspots_requested"]),
            "hotspots_contacted": ",".join(binding["hotspots_covered"]),
            "paratope": paratope,
            "VH_sequence": domains.get("VH", ""), "VL_sequence": domains.get("VL", ""),
            "HCDR3_Kabat": hcdr3.get("sequence") or "",
            "binder_sequence": sequences["full"],
            "i_pDAE": binding["confidence"].get("i_pDAE", ""),
            "i_pTM": binding["confidence"].get("i_pTM", ""),
            "i_pAE": binding["confidence"].get("i_pAE", ""),
            "pLDDT": binding["confidence"].get("pLDDT", ""),
            "Interface_Residues": binding["interface"].get("Interface_Residues", ""),
            "Interface_BuriedArea": binding["interface"].get("Interface_BuriedArea", ""),
            "structure_file": identity["structure"]})
    return rows


def review_package(campaign: hpc.Campaign, campaign_id: str = "", limit: int = 20,
                   destination=None, modality: str = "", shortlisted_only: bool = False,
                   make_zip: bool = True) -> dict:
    """Everything a wet-lab colleague needs, in one folder plus a zip.

    Contains the ranked summary CSV, the binder and VH/VL FASTA, the CDR table,
    the contacted-residue table, the review notes, the original `.cif`
    structures copied unchanged, an HTML report, and a reproducibility record
    naming the git commit, the SLURM job, the target checksum and the
    configuration the campaign actually ran with.

    The campaign's own files are copied, never moved or rewritten. The package
    goes under `results/exports/`, outside the source tree, so a `git pull`
    cannot delete it.
    """
    records = candidate_records(campaign, limit=limit, modality=modality,
                               campaign_id=campaign_id)
    if shortlisted_only:
        records = [record for record in records
                   if record["review"]["status"] in store_module.SHORTLIST_STATES]
    folder = (Path(destination) if destination
              else campaign.folder.parent / "exports" / f"{campaign.folder.name}_review")
    result = {"folder": str(folder), "files": [], "candidates": len(records), "problems": [],
              "zip": ""}
    try:
        folder.mkdir(parents=True, exist_ok=True)
    except OSError as failure:
        result["problems"].append(f"could not create {folder}: {failure}")
        return result

    name = campaign.folder.name
    written: list[str] = []

    def write(filename: str, text: str) -> None:
        try:
            (folder / filename).write_text(text, encoding="utf-8", newline="\n")
            written.append(filename)
        except OSError as failure:
            result["problems"].append(f"{filename}: {failure}")

    if not records:
        write(f"{name}_README.txt",
              "No candidate is in this package.\n\n"
              + ("Nothing in this campaign has been shortlisted yet, and the package was asked "
                 "for shortlisted candidates only.\n" if shortlisted_only else
                 "The campaign has no accepted design. For a short campaign that is an ordinary "
                 "outcome, not a failure: read the rejected candidates and the filters that "
                 "rejected them.\n")
              + "\nNothing was substituted to fill the package.\n")
        result["files"] = written
        return result

    rows = summary_rows(records)
    try:
        with (folder / f"{name}_candidate_summary.csv").open("w", encoding="utf-8",
                                                             newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        written.append(f"{name}_candidate_summary.csv")
    except OSError as failure:
        result["problems"].append(f"candidate summary: {failure}")

    fasta = "".join(candidate_fasta(record) for record in records)
    if fasta:
        write(f"{name}_binders.fasta", fasta)
    write(f"{name}_SEQUENCES_READ_THIS_FIRST.txt",
          "What the FASTA files in this package contain\n"
          "============================================\n\n"
          + CONSTRUCT_NOTE + "\n\n"
          + PREDICTION_NOTE + "\n\n"
          "Model-generated sequence vs expression-ready construct\n"
          "-----------------------------------------------------\n"
          "Every sequence in this package is MODEL-GENERATED. None of them is an\n"
          "expression-ready construct. Turning one into a construct is a separate\n"
          "decision about leader, linker, tag, vector and codon usage that this\n"
          "platform deliberately does not make, because those choices depend on the\n"
          "expression system and on what the assay needs.\n\n"
          "No affinity, no KD, no EC50 and no experimental binding result appears\n"
          "anywhere in this package, because none has been measured.\n")

    columns, cdr_rows = hpc.cdr_table(campaign, limit=limit, modality=modality)
    if cdr_rows:
        try:
            with (folder / f"{name}_CDRs.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns)
                writer.writeheader()
                writer.writerows(cdr_rows)
            written.append(f"{name}_CDRs.csv")
        except OSError as failure:
            result["problems"].append(f"CDR table: {failure}")
        write(f"{name}_CDR_numbering.txt", hpc.NUMBERING_CONVENTION + "\n")

    contact_columns = ["design", "rank", "side", "chain", "residue", "number",
                       "target_sequence_position", "in_loop", "is_requested_hotspot",
                       "confirmed_against_file"]
    contact_rows = []
    for record in records:
        identity, binding = record["identity"], record["binding"]
        requested = set(binding["hotspots_requested"])
        for item in binding["target_contacts"]:
            contact_rows.append({
                "design": identity["design"], "rank": identity["rank"], "side": "target",
                "chain": item["chain"], "residue": item["code"], "number": item["number"],
                "target_sequence_position": item["sequence_position"] or "",
                "in_loop": "",
                "is_requested_hotspot": "yes" if f"{item['chain']}{item['number']}" in requested
                                        else "no",
                "confirmed_against_file": "yes" if item["verified"] else "NO"})
        for item in binding["target_unverified"]:
            contact_rows.append({
                "design": identity["design"], "rank": identity["rank"], "side": "target",
                "chain": "", "residue": "", "number": item["label"],
                "target_sequence_position": "", "in_loop": "", "is_requested_hotspot": "",
                "confirmed_against_file": f"NO - {item['reason']}"})
        for domain in binding["binder_contacts"]:
            for loop, labels in domain["in_loops"].items():
                for label in labels:
                    contact_rows.append({
                        "design": identity["design"], "rank": identity["rank"], "side": "binder",
                        "chain": domain["domain"], "residue": label[:1], "number": label[1:],
                        "target_sequence_position": "", "in_loop": loop,
                        "is_requested_hotspot": "", "confirmed_against_file": "yes"})
            for label in domain["framework"]:
                contact_rows.append({
                    "design": identity["design"], "rank": identity["rank"], "side": "binder",
                    "chain": domain["domain"], "residue": label[:1], "number": label[1:],
                    "target_sequence_position": "", "in_loop": "framework",
                    "is_requested_hotspot": "", "confirmed_against_file": "yes"})
    if contact_rows:
        try:
            with (folder / f"{name}_interface_residues.csv").open("w", encoding="utf-8",
                                                                  newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=contact_columns)
                writer.writeheader()
                writer.writerows(contact_rows)
            written.append(f"{name}_interface_residues.csv")
        except OSError as failure:
            result["problems"].append(f"interface residues: {failure}")

    # The target's own sequence, so the contacted numbers can be read against it.
    hotspots, _coldspots, target_path, target_chain, target_name = campaign_hotspots(campaign)
    if target_path and Path(target_path).is_file():
        mapping = target_residue_map(target_path, target_chain)
        if mapping:
            ordered = sorted(mapping)
            write(f"{name}_target.fasta",
                  f">{target_name or Path(target_path).stem} chain "
                  f"{target_chain or ordered[0][0]} residues {ordered[0][1]}-{ordered[-1][1]} "
                  f"as deposited in {Path(target_path).name}\n"
                  + "".join(mapping[key] for key in ordered) + "\n")
        try:
            shutil.copy2(target_path, folder / Path(target_path).name)
            written.append(Path(target_path).name)
        except OSError as failure:
            result["problems"].append(f"target structure: {failure}")

    reviews = [{"design": record["identity"]["design"], "rank": record["identity"]["rank"],
                "status": record["review"]["status"], "notes": record["review"]["notes"],
                "reviewer": record["review"]["reviewer"],
                "updated_at": record["review"]["updated_at"]} for record in records]
    write(f"{name}_candidate_reviews.json", json.dumps(
        {"campaign": name, "campaign_id": campaign_id,
         "review_states_available": list(store_module.REVIEW_STATES),
         "note": "These are this lab's own review decisions, recorded by the platform's "
                 "persistent store. They are not part of the BindCraft2 output and the "
                 "campaign's own files were not modified to hold them.",
         "reviews": reviews}, indent=2) + "\n")

    store = store_module.store()
    campaign_record = store.campaign(campaign_id) if campaign_id else {}
    reproducibility = {
        "campaign_name": name,
        "campaign_id": campaign_id,
        "results_directory": str(campaign.folder),
        "deployment": campaign_record.get("deployment") or hpc.DEPLOYMENT,
        "project_root": campaign_record.get("project_root") or str(hpc.PROJECT_ROOT),
        "source_tree": campaign_record.get("source_tree") or str(hpc.SOURCE_TREE),
        "git_commit": campaign_record.get("git_commit") or store_module.git_commit(),
        "slurm_job_id": campaign_record.get("slurm_job_id", ""),
        "submitted_at": campaign_record.get("submitted_at", ""),
        "job_status": campaign_record.get("final_status") or campaign_record.get("status", ""),
        "modality": campaign_record.get("modality") or (records[0]["identity"]["modality"]
                                                        if records else ""),
        "target_file": target_path,
        "target_sha256": store_module.checksum(target_path) if target_path else "",
        "target_chain": target_chain,
        "hotspots_requested": hotspots,
        "trajectories_recorded": len(campaign.attempts),
        "candidates_scored": len(campaign.candidates),
        "accepted_designs": len(campaign.ranked),
        "candidates_in_this_package": len(records),
        "configuration_snapshot": _recorded_settings(campaign) or (campaign.metadata or {}),
        "package_written_at": store_module.now(),
        "what_this_is_not": [
            "Not an experimental result. No binding, affinity or expression has been measured.",
            "Not an expression-ready construct. See the SEQUENCES_READ_THIS_FIRST file.",
            "Not a mapped epitope. The contacted residues come from a predicted complex.",
        ]}
    write(f"{name}_reproducibility.json", json.dumps(reproducibility, indent=2, default=str)
          + "\n")

    for relative in ("3_Ranked/!_Ranked.csv", "2_Refolded/!_Refolded.csv",
                     "1_Trajectories/!_Trajectories.csv", "summary.csv"):
        source = campaign.folder / relative
        if source.is_file():
            destination_name = Path(relative).name.lstrip("!_") or Path(relative).name
            try:
                shutil.copy2(source, folder / destination_name)
                written.append(destination_name)
            except OSError as failure:
                result["problems"].append(f"{relative}: {failure}")
    for metadata in sorted(campaign.folder.glob("campaign_metadata*.json")):
        try:
            shutil.copy2(metadata, folder / metadata.name)
            written.append(metadata.name)
        except OSError as failure:
            result["problems"].append(f"{metadata.name}: {failure}")

    structures = folder / "structures"
    structures.mkdir(exist_ok=True)
    for record in records:
        path = Path(record["identity"]["structure_path"] or "")
        if path.is_file():
            try:
                shutil.copy2(path, structures / path.name)
                written.append(f"structures/{path.name}")
            except OSError as failure:
                result["problems"].append(f"{path.name}: {failure}")

    write(f"{name}_report.html", _html_report(name, rows, records, reproducibility))

    result["files"] = written
    if make_zip and written:
        archive = folder.parent / f"{name}_review_package.zip"
        try:
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
                for filename in sorted(set(written)):
                    source = folder / filename
                    if source.is_file():
                        bundle.write(source, arcname=f"{name}_review/{filename}")
            result["zip"] = str(archive)
            result["zip_bytes"] = archive.stat().st_size
        except OSError as failure:
            result["problems"].append(f"zip: {failure}")
    return result


def _html_report(name: str, rows: list, records: list, reproducibility: dict) -> str:
    """A standalone HTML report, using nothing but the standard library.

    No template engine, no CDN and no JavaScript: it has to open from a zip on a
    laptop with no network, which is how a PI will actually read it.
    """
    def cell(value) -> str:
        return html.escape(str(value if value not in (None, "") else "-"))

    style = """
    :root { color-scheme: light dark; }
    body { font: 15px/1.55 -apple-system, "Segoe UI", Roboto, Helvetica, sans-serif;
           margin: 0 auto; max-width: 1100px; padding: 2.5rem 1.5rem 4rem;
           color: #1b1f23; background: #fff; }
    @media (prefers-color-scheme: dark) {
      body { color: #e6e6e6; background: #15171a; }
      table { border-color: #3a3f44; } th { background: #22262b; }
      td, th { border-color: #3a3f44; } .caveat { background: #2a2118; border-color: #6b5120; }
      code, pre { background: #22262b; }
    }
    h1 { font-size: 1.6rem; margin-bottom: .2rem; }
    h2 { font-size: 1.15rem; margin-top: 2.4rem; border-bottom: 1px solid currentColor;
         padding-bottom: .3rem; opacity: .95; }
    h3 { font-size: 1rem; margin-top: 1.6rem; }
    .sub { opacity: .7; margin-top: 0; }
    table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 1rem 0;
            border: 1px solid #d8dde2; }
    th, td { border: 1px solid #d8dde2; padding: .4rem .5rem; text-align: left;
             vertical-align: top; }
    th { background: #f3f5f7; font-weight: 600; white-space: nowrap; }
    td.seq, code, pre { font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
                        font-size: 12px; word-break: break-all; }
    code, pre { background: #f3f5f7; padding: .1rem .3rem; border-radius: 3px; }
    pre { padding: .7rem; overflow-x: auto; white-space: pre-wrap; }
    .caveat { background: #fff8e6; border: 1px solid #e0c060; border-radius: 5px;
              padding: .9rem 1.1rem; margin: 1.2rem 0; }
    .caveat strong { display: block; margin-bottom: .3rem; }
    .pill { display: inline-block; padding: .08rem .45rem; border-radius: 10px;
            border: 1px solid currentColor; font-size: 11px; opacity: .85; }
    """

    pieces = [f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">",
              f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">",
              f"<title>{cell(name)} - experimental review package</title>",
              f"<style>{style}</style></head><body>",
              f"<h1>{cell(name)}</h1>",
              f"<p class=\"sub\">Experimental review package &middot; "
              f"{cell(len(rows))} candidate(s) &middot; written "
              f"{cell(reproducibility['package_written_at'][:19])}</p>",
              "<div class=\"caveat\"><strong>These are computational predictions.</strong>",
              f"<p>{cell(PREDICTION_NOTE)}</p>",
              f"<p>{cell(CONSTRUCT_NOTE)}</p>",
              "<p>No affinity, K<sub>D</sub>, EC<sub>50</sub> or other experimental binding "
              "measurement appears in this package, because none has been made.</p></div>"]

    pieces.append("<h2>Ranked candidate summary</h2><table><thead><tr>")
    shown = ["rank", "design", "review_status", "contacted_target_residues",
             "hotspots_contacted", "HCDR3_Kabat", "i_pDAE", "i_pTM", "pLDDT",
             "Interface_Residues"]
    pieces += [f"<th>{cell(column)}</th>" for column in shown]
    pieces.append("</tr></thead><tbody>")
    for row in rows:
        pieces.append("<tr>" + "".join(
            f"<td class=\"seq\">{cell(row.get(column))}</td>" if column in
            ("contacted_target_residues", "HCDR3_Kabat", "hotspots_contacted")
            else f"<td>{cell(row.get(column))}</td>" for column in shown) + "</tr>")
    pieces.append("</tbody></table>")

    for record in records:
        identity, binding, sequences = record["identity"], binding_of(record), record["sequences"]
        pieces.append(f"<h2>rank {cell(identity['rank'])} &middot; "
                      f"{cell(identity['design'])} "
                      f"<span class=\"pill\">{cell(record['review']['status'])}</span></h2>")
        pieces.append("<h3>Where it binds on the target</h3><table><tbody>")
        for label, value in (("target protein", binding["target_name"]),
                             ("target chain", binding["target_chain"]),
                             ("contacted target residues",
                              ", ".join(item["label"] for item in binding["target_contacts"]
                                        if item["verified"])),
                             ("hotspots requested", ", ".join(binding["hotspots_requested"])),
                             ("hotspots contacted", ", ".join(binding["hotspots_covered"])),
                             ("hotspot coverage", binding["coverage_note"])):
            pieces.append(f"<tr><th>{cell(label)}</th><td>{cell(value)}</td></tr>")
        for key, value in list(binding["confidence"].items()) + \
                list(binding["interface"].items()):
            pieces.append(f"<tr><th>{cell(key)}</th><td>{cell(value)}</td></tr>")
        pieces.append("</tbody></table>")
        if binding["sequence_positions"]:
            pieces.append("<h3>Contacted residues in the target sequence</h3><ul>")
            pieces += [f"<li>{cell(text)}</li>" for text in binding["sequence_positions"]]
            pieces.append("</ul>")
        if binding["target_unverified"]:
            pieces.append("<h3>Reported contacts that could not be confirmed</h3><ul>")
            pieces += [f"<li><code>{cell(item['label'])}</code> &ndash; {cell(item['reason'])}"
                       "</li>" for item in binding["target_unverified"]]
            pieces.append("</ul>")

        pieces.append("<h3>Sequences to evaluate</h3><table><tbody>")
        for domain in sequences["domains"]:
            pieces.append(f"<tr><th>{cell(domain.get('domain'))} "
                          f"({cell(domain.get('length', 0))} aa)</th>"
                          f"<td class=\"seq\">{cell(domain.get('sequence'))}</td></tr>")
            for loop in domain.get("loops", []):
                pieces.append(f"<tr><th>&nbsp;&nbsp;{cell(loop['name'])} "
                              f"<small>{cell(loop['scaffold_span'])}</small></th>"
                              f"<td class=\"seq\">"
                              f"{cell(loop.get('sequence') or 'unavailable: ' + loop['unavailable'])}"
                              f"</td></tr>")
        hcdr3 = sequences.get("hcdr3") or {}
        if hcdr3.get("sequence"):
            pieces.append(f"<tr><th>HCDR3 (Kabat)</th><td class=\"seq\">"
                          f"{cell(hcdr3['sequence'])} ({cell(hcdr3['length'])} aa)</td></tr>")
        pieces.append("</tbody></table>")
        if record["review"]["notes"]:
            pieces.append(f"<h3>Review notes</h3><p>{cell(record['review']['notes'])}</p>")

    pieces.append("<h2>Reproducibility</h2><pre>"
                  + cell(json.dumps(reproducibility, indent=2, default=str)) + "</pre>")
    pieces.append("</body></html>")
    return "".join(pieces)


def binding_of(record: dict) -> dict:
    """The binding block of a record. A named accessor, so the HTML writer reads."""
    return record["binding"]
