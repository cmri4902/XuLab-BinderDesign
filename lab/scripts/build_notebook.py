#!/usr/bin/env python3
"""Generate the platform's primary notebook from this file.

    python lab/scripts/build_notebook.py            # write the notebook
    python lab/scripts/build_notebook.py --check     # fail if it is out of date

Why the notebook is generated
-----------------------------
A `.ipynb` is JSON wrapped around a list of strings. Hand-editing one means
editing JSON; reviewing a change to one means reading a diff of escaped
newlines; and a stray execution count or output blob turns every commit into a
conflict. So the notebook is *built* from this file, which is ordinary Python
that a reviewer can read, and the built file is committed so a user never has to
run a generator.

The notebook stays deliberately short. Everything it does lives in the four
modules beside it - `xulab_hpc`, `xulab_store`, `xulab_library`,
`xulab_inspector` and `xulab_ui` - which are importable, testable and reviewable
outside a notebook. The notebook's job is to create one `Platform` and display
it, which is also what makes it survive a kernel restart: there is almost no
state in it to lose.

Cell ids are fixed here. `lab/scripts/test_notebook_cells.py` drives the cells
by id, so inserting a cell can never silently shift what the tests execute.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
NOTEBOOK = REPOSITORY / "lab" / "notebooks" / "xulab_bindcraft_h200.ipynb"

OVERVIEW = """\
# Xu Lab BindCraft2 - offline binder discovery and review platform

A general-purpose protein binder design platform for the CMRI HPC: pick any protein target,
pick any binder format BindCraft2 supports, submit the campaign to an H200 through SLURM, and
review the results as a researcher and as a PI. Adapted from the official `bindcraft.ipynb`
for **regular Jupyter**; the upstream notebook is untouched.

## The three questions this platform is built around

| Question | Where it is answered |
| --- | --- |
| **Where does the predicted binder bind on the target?** | Section 4, part B - the contacted target residues, each checked against the target file's own coordinates, mapped into the target sequence, with hotspot coverage |
| **What sequences should we evaluate experimentally?** | Section 4, part C - the model's own sequence, VH/VL named by framework evidence, CDR loops annotated, FASTA to copy or download |
| **What does the predicted complex look like?** | Section 4, part D - the design's own structure, target and binder distinguished, epitope, paratope and CDR loops highlighted |

## The interface

One tab widget, four sections, in the order the work happens:

1. **Target & Design** - find or import a target from the offline library, validate it, preview
   it in 3D, configure the binder, write the campaign JSON.
2. **HPC Jobs** - submit to the H200, watch jobs, read logs.
3. **Results & History** - the persistent campaign history, any campaign past or present, the
   result tables, the audit, the classic export.
4. **Binder Inspector** - per candidate: where it binds, what to order, the 3D complex, and
   this lab's own review and shortlist.

## What this notebook does not do

* **It never designs anything in the kernel.** Every campaign is a SLURM batch job, so you can
  close the notebook, log out, and come back to the same campaign.
* **It never claims a GPU ran.** The H200 is only ever evidenced by the job's own log, which the
  launcher writes and `validate_outputs.py` reads.
* **It never starts an H200 job on its own.** Submission needs a button press, and the dry-run
  box is ticked by default.
* **It has no RCSB search and no PDB-ID download.** The compute nodes cannot reach the service,
  so those two routes failed on the machine the platform runs on. Every *local* route is still
  here: the offline library, an upload, a pasted sequence, a path on the cluster, and the
  shipped presets. To use a PDB entry, prepare it where there is a network
  (`python lab/scripts/prepare_target.py --entry 6AL5 --chain A`) and copy the file across.
* **It never turns the acceptance filters off.** That is the Colab demo's shortcut and it makes
  a campaign's output meaningless.

## Nothing here is experimental evidence

An accepted design is a computational result. `i_pDAE`, `i_pTM`, `i_pAE` and pLDDT are
prediction confidence - not affinity, not specificity, not stability, not a probability of
binding. A predicted contact is a contact in a predicted model, not a mapped epitope. No
antigen is validated by anything in this notebook.

**Run order:** cell 1 once per session, then work through the four sections. Sections 3 and 4
work on a campaign that is still running, and on any campaign from months ago.
"""

SETUP_MARKDOWN = """\
## 1 - Set up and check the environment

Imports the helper modules beside this notebook and reports what is actually present. Nothing
is installed and no GPU claim is made: a Jupyter node is not the batch allocation.

This cell also opens the **persistent research memory** on project storage and **rescans the
results root**, so every campaign already on disk - including the historical PD-L1 runs -
appears in section 3 without anything being rerun. Those folders are read, never written.

Which deployment this kernel drives comes entirely from the `XULAB_*` environment variables.
Select a development deployment by sourcing its env file *before* starting Jupyter
(`source lab/scripts/dev_env.sh`), never by editing a tracked file.
"""

SETUP_CODE = """\
# Imports the helper layer beside this notebook and reports what is actually present.
# Nothing is installed and no GPU claim is made: a Jupyter node is not the batch allocation.
import importlib
import os
import sys
from pathlib import Path

NOTEBOOK_DIR = Path.cwd()
for candidate in (NOTEBOOK_DIR, NOTEBOOK_DIR / "lab" / "notebooks",
                  Path(os.environ.get("XULAB_BC2_HOME", "")) / "lab" / "notebooks",
                  Path("/home/ypan/BindCraft2/BindCraft2_deploy/lab/notebooks")):
    if (candidate / "xulab_hpc.py").is_file():
        sys.path.insert(0, str(candidate))
        break

import xulab_hpc as hpc
import xulab_store as xstore
import xulab_library as xlibrary
import xulab_inspector as xinspector
import xulab_ui as xui

# Reloaded so re-running this cell picks up an edited module or a changed
# XULAB_* variable, rather than serving a stale import from a previous session.
for module in (hpc, xstore, xlibrary, xinspector, xui):
    importlib.reload(module)

# One object holds the whole interface and the state the four sections share.
# It is rebuilt from the persistent store every time this cell runs, which is
# why a kernel restart costs nothing: no research lives in a widget.
PLATFORM = xui.Platform()
print(PLATFORM.environment_report())
"""

INTERFACE_MARKDOWN = """\
## 2 - The platform

Four sections in one tab widget. Every control is built from the persistent store and the
filesystem **now** - nothing is restored from a previous session's widget state - so if a
widget ever looks empty or stale, re-run cell 1 and then this cell, and press the Refresh
button in the section you are in.

**Section 1, Target & Design.** The library dropdown lists two kinds of entry: `[prepared]`
targets this platform has written and recorded, and `[library]` raw files sitting in the
configured directories. A prepared record carries its chain, sequence, numbering, structural
metadata and the checksums of both the original and the prepared file - and it says plainly
whether a campaign has ever used it. **Saving a target is not testing it.** Chain selection is
never done for you when a file holds more than one polymer chain, because in a complex the
longest chain is usually the antibody rather than the antigen. Nothing is ever renumbered.

**Section 2, HPC Jobs.** `sbatch lab/slurm/run_bindcraft_h200.slurm <settings.json>` on the
proven configuration. The launcher is unchanged. Dry run is on by default, and a campaign
aimed at an occupied results directory is refused unless it is explicitly a resume.

**Section 3, Results & History.** The campaign history lives in a SQLite file on project
storage beside the results it describes, so it survives a kernel restart, a second notebook and
a replacement of the source tree. Every campaign records its target and that target's checksum,
its modality, its full configuration snapshot, the source commit, the SLURM job, the timestamps,
the counts and the results directory.

**Section 4, Binder Inspector.** The scientific heart. Everything shown is read from the
campaign's own output files: no sequence, residue or metric is synthesised, no candidate is
invented to fill a list, and a residue label that does not check out against the structure is
reported as unconfirmed rather than drawn in the wrong place. Reviews and PI notes are stored
separately - **the original ranking CSV and `.cif` files are never modified.**
"""

INTERFACE_CODE = """\
display(PLATFORM.interface())
"""

ADVANCED_MARKDOWN = """\
## 3 - Direct access to every helper, and reading the outcome honestly

The interface above is a convenience over five importable modules. Nothing is hidden behind it:
anything the buttons do can be done in a cell, which is the route to take for a one-off query,
a bulk operation or a script.

| Module | What it owns |
| --- | --- |
| `hpc` (`xulab_hpc`) | paths, environment report, structure reading and target preparation, campaign settings, SLURM submission and job tracking, result loading, VH/VL and CDR annotation, py3Dmol views, export, validator |
| `xstore` | the persistent memory: targets, campaigns, candidates, reviews, shortlist, schema migration and backup |
| `xlibrary` | the offline target library: discovery, validation, 3D preview, importing and saving a prepared target |
| `xinspector` | campaign rediscovery, the per-candidate Inspector record, the 3D complex, the experimental review package |
| `xui` | the four sections above |

The cell below is a menu of the calls worth knowing; everything in it is commented out, so
running the cell does nothing until you uncomment a line.

### Reading the outcome honestly

* **Zero accepted designs** after a short campaign is an ordinary result. Raise
  `max_trajectories` and resubmit; the campaign resumes into the same folder.
* **An accepted design is a computational result.** `i_pDAE`, `i_pTM` and pLDDT are prediction
  confidence, not affinity, specificity or stability. Nothing in this notebook is experimental
  evidence of binding.
* **A predicted contact is a prediction.** The contacted target residues in section 4 and the
  highlights in its 3D view are read from the complex the pipeline predicted. They are not a
  mapped epitope.
* **A model-generated sequence is not a construct.** No leader, tag, linker, protease site or
  vector is included, and the review package says so in a file of its own.
* **A prepared target is not a tested target.** The library marks a target as used only when a
  campaign has actually been submitted against it, with the job id as the evidence.
* **GPU use is proven only by the job log.** This kernel never asserts that an H200 ran.
* **Source and data are separate trees.** The source copy lives in `$HOME`, everything a
  campaign writes lives under the project root, and both are printed by cell 1. Replacing the
  source cannot delete a campaign, and results never consume the HOME quota.
* **Which deployment you are on is printed by cell 1.** A development deployment has its own
  source tree, project root, targets, results, logs, job registry and research memory; nothing
  it submits can write into the production tree.

### Starting from scratch on the HPC

```bash
# once, on a login node, for whichever deployment you are setting up
mkdir -p "$XULAB_PROJECT_ROOT"/{results,logs,cache/jax,tmp,targets/prepared,targets/library}
cd "$XULAB_BC2_HOME"
bash lab/scripts/hpc_preflight.sh          # must print RESULT: READY

# drop any prepared structures into the library so the dropdown finds them
cp /wherever/my_targets/*.pdb "$XULAB_PROJECT_ROOT"/targets/library/

# then, in Jupyter
#   open lab/notebooks/xulab_bindcraft_h200.ipynb with the bindcraft2 kernel
#   run cell 1, then work through the four sections
```

Upstream documentation: `docs/source/installation.md`, `docs/source/reference.md`,
`docs/source/outputs.md`. Xu Lab deployment notes: `README_XULAB.md`, `lab/README.md`.
"""

ADVANCED_CODE = '''\
# Every call below is commented out. Uncomment what you need; nothing runs as it stands.

# --- the offline target library -------------------------------------------------
# print(xlibrary.library_summary(refresh=True))              # what the library holds
# for label, value in xlibrary.library_options()["options"]: print(label)
# columns, rows = xlibrary.library_table()                   # the library as a table
# display(hpc.as_frame(columns, rows, columns))
# report = xlibrary.validation_report("/path/to/target.pdb", "A", hotspots="A162,A219-222")
# print("\\n".join(xlibrary.report_lines(report)))
# view, notes = xlibrary.preview_target("/path/to/target.pdb", "A", "A162"); view.show()
# saved = xlibrary.save_prepared_target("/path/to/file.cif", chain="A", name="my_target")

# --- the persistent memory ------------------------------------------------------
# store = xstore.store()
# print(store.status.summary())                              # where it is, which schema
# store.targets("cd19")                                      # library records, filtered
# store.campaigns()                                          # every campaign ever recorded
# store.shortlist()                                          # everything anybody marked
# store.review_counts()                                      # how many in each review state
# store.mark_target_tested(target_id, "campaign X job 123")   # needs its evidence

# --- campaigns ------------------------------------------------------------------
# xinspector.rediscover_campaigns()                          # re-read the results root
# xinspector.sync_job_statuses()                             # refresh statuses from SLURM
# columns, rows = xinspector.campaign_history()
# display(hpc.as_frame(columns, rows, columns))
# campaign = hpc.load_campaign("/project/.../results/<name>")
# print(campaign.summary())

# --- one candidate, completely --------------------------------------------------
# records = xinspector.candidate_records(campaign, limit=10, campaign_id="<id>")
# print("\\n".join(xinspector.candidate_lines(records[0])))
# print(xinspector.candidate_fasta(records[0]))
# view, notes = xinspector.show_candidate(campaign, records[0],
#                                         highlight=("epitope", "paratope", "CDRs"))
# view.show()
# built = xinspector.review_package(campaign, campaign_id="<id>", limit=20)

# --- the original helpers, all still here ---------------------------------------
# hpc.top_designs(campaign, limit=10)                        # the Top 10 report
# hpc.cdr_table_view(campaign, limit=10)                     # the annotated loop table
# hpc.domain_fasta(campaign, limit=10)                       # VH/VL FASTA
# hpc.export_campaign(campaign, limit=20)                    # the classic export
# hpc.validate_campaign(campaign.folder, log_glob=str(hpc.LOGS_ROOT / "xulab_bc2_*.out"))
# hpc.rcsb_search("CD19")                                    # needs a network; the UI
# hpc.rcsb_entry_report("6AL5")                              #   no longer offers these,
# hpc.rcsb_download("6AL5")                                  #   the functions remain
'''


def cells() -> list[dict]:
    def markdown(identifier: str, text: str) -> dict:
        return {"cell_type": "markdown", "id": identifier, "metadata": {},
                "source": _lines(text)}

    def code(identifier: str, text: str) -> dict:
        return {"cell_type": "code", "id": identifier, "metadata": {},
                "execution_count": None, "outputs": [], "source": _lines(text)}

    return [
        markdown("xulab-overview", OVERVIEW),
        markdown("xulab-md-setup", SETUP_MARKDOWN),
        code("xulab-setup", SETUP_CODE),
        markdown("xulab-md-interface", INTERFACE_MARKDOWN),
        code("xulab-interface", INTERFACE_CODE),
        markdown("xulab-md-advanced", ADVANCED_MARKDOWN),
        code("xulab-advanced", ADVANCED_CODE),
    ]


def _lines(text: str) -> list[str]:
    """A cell's source as nbformat wants it: one string per line, newline kept."""
    stripped = text.rstrip("\n")
    pieces = stripped.split("\n")
    return [piece + "\n" for piece in pieces[:-1]] + [pieces[-1]]


def notebook() -> dict:
    return {
        "cells": cells(),
        "metadata": {
            "kernelspec": {"display_name": "bindcraft2", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> int:
    text = json.dumps(notebook(), indent=1, ensure_ascii=False) + "\n"
    if "--check" in sys.argv:
        current = NOTEBOOK.read_text(encoding="utf-8") if NOTEBOOK.is_file() else ""
        if current == text:
            print(f"RESULT: PASS - {NOTEBOOK.relative_to(REPOSITORY)} is up to date")
            return 0
        print(f"RESULT: FAIL - {NOTEBOOK.relative_to(REPOSITORY)} does not match this "
              "generator; run: python lab/scripts/build_notebook.py")
        return 1
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {NOTEBOOK} ({len(text)} bytes, {len(cells())} cells)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
