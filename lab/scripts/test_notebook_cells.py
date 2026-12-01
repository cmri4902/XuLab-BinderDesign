#!/usr/bin/env python3
"""Execute the notebook's cells and drive every callback of all four sections.

A notebook cell that raises on the HPC wastes an allocation and a day, so the
cells are executed here in a plain Python process: the cell source is read
straight out of the `.ipynb` by cell id, run with `ipywidgets` and `pandas`
present, and every button callback of every section is then invoked by hand.

Nothing here touches the network, a GPU or a real deployment. `XULAB_*` points
at a temporary directory, the research memory is a scratch SQLite file, and no
`sbatch` is reachable, so a submission is exercised as a dry run and as a
refusal. This is safe to run on a login node and on a Windows workstation.

Covered: the setup cell, the interface cell, the advanced cell, and in the
interface - section 1 (every target source, the library, validation, the
residue picker, saving, every modality, writing the campaign JSON), section 2
(submission guards, status, logs, sync, cancel), section 3 (history, loading any
campaign, audit, classic export), section 4 (candidate records, navigation,
both 3D views, FASTA, reviews, the review package). Finally, a fresh `Platform`
is built to prove that nothing the researcher did lived in a widget.

What it cannot prove: the rendering, which needs a browser and `py3Dmol`. A
missing `py3Dmol` is reported by the code as a readable message and counts as a
pass here, because that is the required behaviour on a closed network.

    python lab/scripts/test_notebook_cells.py

Exit 0 every cell and callback ran, 1 otherwise.
"""

from __future__ import annotations

import importlib
import io
import json
import os
import sys
import tempfile
import traceback
from contextlib import redirect_stdout
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
NOTEBOOK = REPOSITORY / "lab" / "notebooks" / "xulab_bindcraft_h200.ipynb"
sys.path.insert(0, str(REPOSITORY / "lab" / "notebooks"))
sys.path.insert(0, str(REPOSITORY / "lab" / "scripts"))

SCRATCH = Path(tempfile.mkdtemp(prefix="xulab_notebook_test_"))
os.environ["XULAB_BC2_HOME"] = str(REPOSITORY)
os.environ["XULAB_DEPLOYMENT"] = "test"
os.environ["XULAB_PROJECT_ROOT"] = str(SCRATCH / "project")
os.environ["XULAB_RESULTS"] = str(SCRATCH / "project" / "results")
os.environ["XULAB_LOGS"] = str(SCRATCH / "project" / "logs")
os.environ["XULAB_TARGETS"] = str(SCRATCH / "targets")
os.environ["XULAB_MEMORY"] = str(SCRATCH / "memory.sqlite3")
# Generated campaign JSON would otherwise land in the checked-out source tree.
os.environ["XULAB_TARGET_LIBRARY"] = os.pathsep.join([
    str(SCRATCH / "targets"), str(REPOSITORY / "lab" / "targets"),
    str(REPOSITORY / "settings" / "target")])

import xulab_hpc as hpc                                               # noqa: E402
import xulab_store as store_module                                    # noqa: E402
import xulab_library as library                                       # noqa: E402
import xulab_inspector as inspector                                   # noqa: E402
import xulab_ui as ui                                                 # noqa: E402
import test_scfv_annotation as fixtures                               # noqa: E402

for module in (hpc, store_module, library, inspector, ui):
    importlib.reload(module)


def redirect_generated_configs() -> None:
    """Send generated campaign JSON to the scratch directory, not the checkout.

    `xulab_hpc.GENERATED_CONFIGS` is `<source tree>/lab/configs/generated`, which
    is correct in use: a campaign's settings file belongs beside the source copy
    that will run it. In this suite the source tree is the developer's own
    checkout, so writing there would leave fixture files in the working tree
    after every run.

    This has to be re-applied after the notebook's setup cell runs, because that
    cell reloads the helper modules - which is itself the behaviour that lets a
    user re-run cell 1 after editing a module, so it is not something to work
    around in the product.
    """
    hpc.GENERATED_CONFIGS = SCRATCH / "generated_configs"


redirect_generated_configs()

# Cells by their notebook id, so inserting a cell cannot silently shift the test.
SETUP_CELL, INTERFACE_CELL, ADVANCED_CELL = "xulab-setup", "xulab-interface", "xulab-advanced"
ALL_CELLS = (SETUP_CELL, INTERFACE_CELL, ADVANCED_CELL)

FAILURES: list[str] = []
EXAMPLE_TARGET = REPOSITORY / "lab" / "targets" / "CD19_ECD.pdb"


def report(description: str, failure: BaseException | None = None) -> None:
    if failure is None:
        print(f"  ok    {description}")
    else:
        FAILURES.append(description)
        print(f"  FAIL  {description}: {type(failure).__name__}: {failure}")
        traceback.print_exception(failure)


def check(description: str, condition) -> None:
    report(description, None if condition else AssertionError("condition was false"))


def drive(description: str, function) -> str:
    """Run a callback with its output captured; a raise is a failure, not a stop."""
    captured = io.StringIO()
    try:
        with redirect_stdout(captured):
            function()
        report(description)
    except Exception as failure:                                      # noqa: BLE001
        report(description, failure)
    return captured.getvalue()


def cell_sources() -> dict:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    found = {cell.get("id"): "".join(cell["source"]) for cell in notebook["cells"]
             if cell["cell_type"] == "code"}
    missing = [name for name in ALL_CELLS if name not in found]
    if missing:
        raise RuntimeError(f"the notebook has no code cell with id {missing}")
    return found


def write_campaign_fixtures() -> dict:
    """The campaigns the result sections read: an scFv one, a binder one, an empty one."""
    heavy, light = fixtures.designed_scfv()
    other_heavy, other_light = fixtures.designed_scfv(hcdr3="WYRGPFDAYMDVKTGGYS")
    results = Path(os.environ["XULAB_RESULTS"])
    results.mkdir(parents=True, exist_ok=True)
    return {
        "antibody": fixtures.write_fixture(results, "scfv_fixture", "scFv", [
            {"name": "design_a", "chains": [heavy, light], "epitope": "E1,P3"},
            {"name": "design_b", "chains": [other_heavy, other_light]},
            {"name": "design_c", "chains": [heavy, light], "structure": False},
        ], with_target_file=True),
        "binder": fixtures.write_fixture(results, "binder_fixture", "binder", [
            {"name": "binder_design_1", "chains": ["SPEELLRKAREWAKKHGLSEEEAKKLLEELRK"]},
        ]),
        "empty": fixtures.write_fixture(results, "nothing_accepted", "scFv", []),
    }


# --------------------------------------------------------------------------- #
# the cells themselves
# --------------------------------------------------------------------------- #

def run_cells() -> dict:
    """Execute the three code cells the way Jupyter would, in order."""
    print("\nthe notebook's own cells")
    sources = cell_sources()
    namespace: dict = {"display": lambda *args, **kwargs: None,
                       "__name__": "__main__"}
    captured = io.StringIO()
    try:
        with redirect_stdout(captured):
            for name in ALL_CELLS:
                exec(compile(sources[name], f"<{name}>", "exec"), namespace)   # noqa: S102
        report("the setup, interface and advanced cells all execute")
    except Exception as failure:                                      # noqa: BLE001
        report("the setup, interface and advanced cells all execute", failure)
        print(captured.getvalue())
        return {}

    text = captured.getvalue()
    check("the setup cell prints the deployment it is driving",
          "deployment    : test" in text)
    check("the setup cell prints the project root", str(hpc.PROJECT_ROOT) in text)
    check("the setup cell reports the research memory", "persistent research memory" in text)
    check("the setup cell reports the offline target library", "offline target library" in text)
    check("the setup cell rescans the results root", "campaign folders found" in text)
    check("the setup cell names the source commit", "source commit :" in text)
    check("the setup cell makes no GPU claim",
          "GPU use remains unproven" in text or "BLOCKED" in text)
    check("the setup cell builds a Platform", isinstance(namespace.get("PLATFORM"), ui.Platform))
    check("the advanced cell runs every line commented out, so it does nothing",
          namespace.get("store") is None)
    for name in ("hpc", "xstore", "xlibrary", "xinspector", "xui"):
        check(f"the setup cell exposes {name}", name in namespace)
    return namespace


# --------------------------------------------------------------------------- #
# section 1 - Target & Design
# --------------------------------------------------------------------------- #

def run_target_and_design(platform) -> None:
    print("\nsection 1 - Target & Design")
    drive("the section builds", platform.target_and_design)
    form = platform._target_tab

    check("the RCSB search box is gone from the interface",
          not any("RCSB" in str(option) for option in form["source"].options))
    check("the PDB-ID download route is gone too",
          not any("PDB ID" in str(option) for option in form["source"].options))
    check("five local target routes remain", len(form["source"].options) == 5)
    for expected in ("the offline target library", "upload a file", "paste a sequence",
                     "a file on the cluster", "a shipped BindCraft2 preset"):
        check(f"the route {expected!r} is offered", expected in form["source"].options)

    for option in form["source"].options:
        def lay(option=option):
            form["source"].value = option
            form["on_source"]()
        drive(f"the route {option!r} lays out", lay)

    # -- the library ------------------------------------------------------- #
    def read_library():
        form["source"].value = "the offline target library"
        form["on_source"]()
        form["refill_catalogue"](refresh=True)
        for label, value in form["catalogue"].options:
            if value and value.get("kind") == "file" and "CD19_ECD.pdb" in label:
                form["catalogue"].value = value
                break
        else:
            raise AssertionError("the committed example target was not discovered")
        form["read_catalogue"]()
    text = drive("the library finds and reads the committed example target", read_library)
    check("reading it reports the chains present", "chains present in the coordinates" in text)
    check("reading it reports the numbering as deposited", "21-277 as deposited" in text)
    check("reading it reports the unmodelled loops", "40-47, 138-152, 177-183" in text)
    check("reading it reports the structural limitations",
          "structural limitations of this target" in text)
    check("reading it refuses to claim the site is reachable", "NOT ESTABLISHED" in text)
    check("a single-chain file selects its chain", form["chain"].value == "A")
    check("the residue picker is filled from the coordinates",
          len(form["residue_picker"].options) == 227)

    def pick():
        form["residue_picker"].value = tuple(
            value for _label, value in form["residue_picker"].options[:3])
        form["collect_hot"]()
    drive("residues picked from the validated list become hotspots", pick)
    check("and land in the hotspot box", form["hotspots"].value == "A21,A22,A23")

    def pick_nothing():
        form["residue_picker"].value = ()
        form["collect_hot"]()
    text = drive("picking nothing asks for a selection", pick_nothing)
    check("explaining that the list only holds residues that exist",
          "actually present in the coordinates" in text)

    drive("validation re-runs on demand", form["validate"])
    text = drive("the 3D preview either renders or says py3Dmol is missing", form["preview"])
    check("and a missing py3Dmol is a readable message, not a traceback",
          "py3Dmol" in text or "chain A" in text)

    # -- saving ------------------------------------------------------------ #
    def save():
        form["name"].value = "notebook_test_target"
        form["hotspots"].value = "A162,A219-222"
        form["save_target"]()
    text = drive("'save to library & add' prepares, records and queues a target", save)
    check("the save reports where the prepared file went", "prepared file      :" in text)
    check("the save reports that the original is kept separately",
          "original kept at   :" in text)
    check("the save reports the original's checksum", "sha256 (original)  :" in text)
    check("the save states that the target has NOT been used by a campaign",
          "used by a campaign : NO - saving a target is not testing it" in text)
    check("the save states that nothing was renumbered",
          "author numbering, unchanged" in text)
    check("one target is queued for the campaign", len(platform.targets) == 1)
    entry = platform.targets[0]
    check("the queued entry carries name, path, chain and hotspots",
          set(entry) == {"name", "target_path", "chains", "hotspots"})
    check("the queued entry points at the prepared file, not the original",
          "prepared" in entry["target_path"])
    check("the original example target is untouched on disk", EXAMPLE_TARGET.is_file())

    before = len(store_module.store().targets())
    drive("saving the same selection again updates the one record", form["save_target"])
    check("so the library did not gain a duplicate",
          len(store_module.store().targets()) == before)
    # A second save queues the entry again, which is what pressing the button
    # twice means: the queue is a list of settings entries, not a set.
    queued_after_duplicate = len(platform.targets)

    # -- an ambiguous chain must be refused -------------------------------- #
    import test_target_tools as target_tests
    two_chain = SCRATCH / "two_chain.pdb"
    target_tests.pdb_fixture(two_chain)

    def ambiguous():
        form["source"].value = "a file on the cluster"
        form["on_source"]()
        form["file_path"].value = str(two_chain)
        form["read_path"]()
    text = drive("a two-chain file is read", ambiguous)
    check("both chains are listed", "chains present in the coordinates" in text)
    check("nothing is pre-selected", not form["chain"].value)
    check("and the form says why it will not guess",
          "longest chain is usually not the antigen" in text)
    text = drive("saving without a chain is refused", form["save_target"])
    check("nothing was queued",
          len(platform.targets) == queued_after_duplicate)
    check("and the refusal explains itself", "does not guess" in text)

    def missing_path():
        form["file_path"].value = str(SCRATCH / "no_such_file.pdb")
        form["read_path"]()
    text = drive("a path that is not a file is a readable error", missing_path)
    check("naming the file and the alternative",
          "not a file on this machine" in text and "library dropdown" in text)

    # -- a pasted sequence ------------------------------------------------- #
    def paste():
        form["source"].value = "paste a sequence"
        form["on_source"]()
        form["pasted"].value = ">pasted\nACDEFGHIKLMNPQRSTVWY"
        form["name"].value = "notebook_pasted"
        form["hotspots"].value = ""
        form["save_target"]()
    drive("a pasted sequence is saved as a sequence target", paste)
    check("the pasted target was queued",
          len(platform.targets) == queued_after_duplicate + 1)
    check("the sequence target carries no chain", "chains" not in platform.targets[-1])
    check("and points at a FASTA file", platform.targets[-1]["target_path"].endswith(".fasta"))
    queued = len(platform.targets)

    def bad_paste():
        form["pasted"].value = "this is not a protein 12345"
        form["save_target"]()
    text = drive("a non-protein paste is refused", bad_paste)
    check("with the reason", "not a protein sequence" in text)
    check("and nothing extra is queued", len(platform.targets) == queued)

    # -- a shipped preset -------------------------------------------------- #
    def shipped():
        form["source"].value = "a shipped BindCraft2 preset"
        form["on_source"]()
        form["save_target"]()
    drive("a shipped preset is saved and queued", shipped)
    check("the preset was queued", len(platform.targets) == queued + 1)

    # -- an upload with nothing chosen ------------------------------------- #
    def empty_upload():
        form["source"].value = "upload a file"
        form["on_source"]()
        form["read_upload"]()
    text = drive("an empty upload asks for a file", empty_upload)
    check("rather than raising", "choose a file first" in text)

    # -- Feature 3: every modality ----------------------------------------- #
    for label, modality in hpc.BINDER_TYPES.items():
        def switch(label=label):
            form["binder_type"].value = label
            form["on_type"]()
        drive(f"the modality {label!r} configures its own controls", switch)
        scaffolded = modality in hpc.SCAFFOLDED_TYPES
        check(f"{label!r} hides the length boxes only when the scaffold decides them",
              (form["shortest"].layout.display == "none") == scaffolded)
        check(f"{label!r} shows the copy count only for a homo-oligomer",
              (form["copies"].layout.display is None) == (modality == "homo_oligomer"))

    # -- writing the campaign JSON ----------------------------------------- #
    def write_scfv():
        while len(platform.targets) > 1:
            platform.targets.pop()
        form["binder_type"].value = "scFv"
        form["on_type"]()
        form["campaign_name"].value = "notebook_test_campaign"
        form["properties"].value = ("human-like sequence",)
        form["write"]()
    text = drive("'write the campaign JSON' runs for an scFv campaign", write_scfv)
    check("the deployment is printed with the settings", "deployment      : test" in text)
    check("a settings file was written",
          platform.config_path and Path(platform.config_path).is_file())
    settings = json.loads(Path(platform.config_path).read_text(encoding="utf-8"))
    check("the settings name the scFv modality", settings["modality"] == ["scFv"])
    check("the settings carry the prepared target",
          settings["targets"][0]["target_path"].endswith(".pdb"))
    check("the settings carry the hotspots as normalised",
          settings["targets"][0]["hotspots"] == "A162,A219,A220,A221,A222")
    check("the settings ask for 10 designs and 500 trajectories",
          (settings["number_of_final_designs"], settings["max_trajectories"]) == (10, 500))
    check("an advanced property preset reaches the settings", settings.get("humanize") is True)
    check("the settings resume into the same folder", settings["resume"] is True)
    check("the project folder is under this deployment's results root",
          settings["project_folder"].startswith(str(hpc.RESULTS_ROOT)))
    check("no binder_lengths is written for a scaffolded format",
          "binder_lengths" not in settings)

    def write_denovo():
        form["binder_type"].value = "de novo binder"
        form["on_type"]()
        form["write"]()
    drive("'write the campaign JSON' still serves a de novo binder campaign", write_denovo)
    settings = json.loads(Path(platform.config_path).read_text(encoding="utf-8"))
    check("a de novo binder campaign writes binder_lengths",
          isinstance(settings.get("binder_lengths"), list))

    def bad_extra():
        form["extra_json"].value = "{not valid json"
        form["write"]()
    text = drive("invalid extra settings are refused", bad_extra)
    check("with the reason", "not valid JSON" in text)
    form["extra_json"].value = ""

    def occupied():
        form["resume"].value = False
        form["campaign_name"].value = "scfv_fixture"      # a folder that already exists
        form["write"]()
    text = drive("a campaign aimed at an occupied results directory is refused", occupied)
    check("and says which campaign owns it", "REFUSED" in text and "already owns" in text)

    def resuming():
        form["resume"].value = True
        form["write"]()
    text = drive("the same campaign with resume on is written", resuming)
    check("and notes that it will continue the existing campaign",
          "resume' is on, so this submission will continue it" in text)

    def no_target():
        platform.targets.clear()
        form["write"]()
    text = drive("writing with no target is refused", no_target)
    check("asking for one", "queue a target above first" in text)

    drive("'remove queued targets' clears the queue without deleting anything",
          form["clear"])
    check("the queue is empty", not platform.targets)
    check("but the library still holds its records",
          len(store_module.store().targets()) >= 2)


# --------------------------------------------------------------------------- #
# section 2 - HPC Jobs
# --------------------------------------------------------------------------- #

def run_hpc_jobs(platform, form_targets) -> None:
    print("\nsection 2 - HPC Jobs")
    drive("the section builds", platform.hpc_jobs)
    form = platform._jobs_tab

    check("dry run is on by default, so no allocation is started by accident",
          form["dry_run"].value is True)

    text = drive("submitting with no campaign JSON is refused", form["submit"])
    # The previous section left a config behind, so clear it to test the refusal.
    saved_config, platform.config_path = platform.config_path, None
    text = drive("submitting with no campaign JSON is refused", form["submit"])
    check("asking for one first", "write a campaign JSON in section 1 first" in text)
    check("and saying nothing was submitted", "Nothing was submitted" in text)
    platform.config_path = saved_config

    # A campaign JSON aimed at the production tree must be refused outright.
    platform.targets.extend(form_targets)
    platform.settings = {"campaign_name": "leaky", "modality": ["scFv"],
                         "project_folder": "/project/yli4/ypan/bindcraft/results/leaky"}
    text = drive("a campaign aimed at the production project tree is refused",
                 form["submit"])
    check("naming both paths",
          "REFUSED" in text and "/project/yli4/ypan/bindcraft" in text
          and str(hpc.PROJECT_ROOT) in text)
    check("and submitting nothing", "Nothing was submitted" in text)

    platform.settings = {"campaign_name": "notebook_test_campaign", "modality": ["scFv"],
                         "resume": True,
                         "project_folder": str(hpc.RESULTS_ROOT / "notebook_test_campaign")}
    text = drive("a dry run prints the command and submits nothing", form["submit"])
    check("the sbatch command is printed", "sbatch" in text and "--parsable" in text)
    check("it exports this deployment's source tree",
          f"XULAB_BC2_HOME={hpc.SOURCE_TREE}" in text)
    check("it exports this deployment's project root",
          f"XULAB_PROJECT_ROOT={hpc.PROJECT_ROOT}" in text)
    check("it writes its logs into this deployment's log directory",
          str(hpc.LOGS_ROOT) in text)
    check("nothing was submitted", platform.submission.job_id == "")
    check("and the cell says so", "Nothing was submitted" in text)
    check("and offers the way to submit for real", "Untick 'dry run'" in text)

    drive("'refresh status' reads the job registry", form["refresh"])
    drive("'show log tail' handles having no log", form["log"])
    drive("'sync into history' handles having no SLURM", form["sync"])
    drive("'cancel this job' handles having no job", form["cancel"])
    platform.targets.clear()


# --------------------------------------------------------------------------- #
# section 3 - Results & History
# --------------------------------------------------------------------------- #

def run_results_and_history(platform, campaigns) -> None:
    print("\nsection 3 - Results & History")
    drive("the section builds", platform.results_and_history)
    form = platform._results_tab

    text = drive("the history is listed", lambda: form["refill_history"](rescan=True))
    check("every fixture campaign is in it",
          all(name in text for name in ("scfv_fixture", "binder_fixture",
                                        "nothing_accepted")))
    check("the history says it comes from project storage, not widget state",
          "not\nfrom widget state" in text or "not from widget state" in text)
    check("the campaign picker offers them", len(form["picker"].options) >= 3)

    def narrow():
        form["search"].value = "binder_fixture"
        form["refill_history"]()
    drive("the history search narrows the list", narrow)
    check("to the one campaign named", len(form["picker"].options) == 1)
    form["search"].value = ""
    form["refill_history"]()

    for label, folder in (("the scFv campaign", campaigns["antibody"]),
                          ("the de novo binder campaign (the PD-L1 path)", campaigns["binder"]),
                          ("a campaign with nothing accepted", campaigns["empty"])):
        def load(folder=folder):
            form["elsewhere"].value = ""
            for option_label, value in form["picker"].options:
                if folder.name in option_label:
                    form["picker"].value = value
                    break
            else:
                raise AssertionError(f"{folder.name} is not in the picker")
            form["load"]()
        text = drive(f"loading {label}", load)
        check(f"{label} is loaded", platform.campaign is not None
              and platform.campaign.folder == folder)
        check(f"{label} has a record in the research memory", bool(platform.campaign_id))
        check(f"{label} prints its summary", "campaign folder :" in text)
        if folder is campaigns["empty"]:
            check("a campaign with nothing accepted says that is an ordinary outcome",
                  "ordinary outcome" in text)

    def load_by_path():
        form["elsewhere"].value = str(campaigns["antibody"])
        form["load"]()
    drive("loading a campaign by full path", load_by_path)
    check("works and records it", platform.campaign.folder == campaigns["antibody"])

    def load_missing():
        form["elsewhere"].value = str(SCRATCH / "no_such_campaign")
        form["load"]()
    text = drive("loading a campaign folder that is not there", load_missing)
    check("is a readable error that changes nothing",
          "campaign folder not found" in text)
    form["elsewhere"].value = str(campaigns["antibody"])
    form["load"]()
    form["elsewhere"].value = ""

    text = drive("'export results (classic)' runs", form["export"])
    check("and reports the folder it wrote", "folder    :" in text)
    check("the original export is still available", platform.export is not None)
    drive("'run the validator' runs", form["audit"])


# --------------------------------------------------------------------------- #
# section 4 - Binder Inspector
# --------------------------------------------------------------------------- #

def run_binder_inspector(platform, campaigns) -> None:
    print("\nsection 4 - Binder Inspector")
    drive("the section builds", platform.binder_inspector)
    form = platform._inspector_tab

    text = drive("'refresh candidates' reads the loaded campaign", form["refresh"])
    check("three accepted candidates are read", len(platform.records) == 3)
    check("in the pipeline's own ranking order",
          [record["identity"]["rank"] for record in platform.records] == ["1", "2", "3"])
    check("the picker shows each candidate's review state",
          all("[" in label for label, _value in form["picker"].options))
    check("the candidate report names where it binds",
          "B. WHERE IT BINDS ON THE TARGET" in text)
    check("the candidate report names the sequences to evaluate",
          "C. SEQUENCES TO EVALUATE EXPERIMENTALLY" in text)
    check("the candidate report says what the sequence is not",
          "WHAT THIS SEQUENCE IS NOT" in text)
    check("the candidate report refuses to call a prediction evidence",
          "not a mapped epitope" in text)

    drive("Next walks the ranking", form["next"])
    check("and moves the selection", form["picker"].value == 1)
    drive("Previous walks back", form["previous"])
    check("to where it was", form["picker"].value == 0)

    check("the FASTA box holds the candidate's own sequence",
          form["fasta_box"].value.startswith(">design_a"))
    text = drive("'write FASTA to a file' writes it", form["download"])
    check("and repeats the construct caveat with it", "does NOT include" in text)

    text = drive("'show the 3D complex' either renders or explains itself", form["show"])
    check("and a missing py3Dmol is a readable message",
          "py3Dmol" in text or "chain" in text)

    def compare():
        form["mode"].value = "Compare View"
        form["on_mode"]()
        form["show"]()
    text = drive("Compare View either renders or explains itself", compare)
    check("Compare View offers up to 10 complexes", form["how_many"].max == 10)
    form["mode"].value = "Individual View"
    form["on_mode"]()

    for highlight in (("epitope",), ("paratope",), ("CDRs",),
                      ("epitope", "paratope", "CDRs"), ()):
        def draw(highlight=highlight):
            form["highlight"].value = highlight
            form["show"]()
        drive(f"the highlight {highlight} is accepted", draw)
    form["highlight"].value = ("epitope",)

    for colour in ("chain", "pLDDT"):
        def recolour(colour=colour):
            form["colour_by"].value = colour
            form["show"]()
        drive(f"colouring by {colour} is accepted", recolour)

    # -- Feature 6: reviews ------------------------------------------------ #
    before = store_module.checksum(campaigns["antibody"] / "3_Ranked" / "!_Ranked.csv")
    for state in store_module.REVIEW_STATES:
        def mark(state=state):
            form["status"].value = state
            form["notes"].value = f"recorded as {state}"
            form["reviewer"].value = "test reviewer"
            form["save_review"]()
        text = drive(f"a candidate can be marked {state!r}", mark)
        check(f"{state!r} is stored",
              store_module.store().review(platform.campaign_id,
                                          "design_a")["status"] == state)
    check("marking a candidate did not touch the campaign's ranking CSV",
          store_module.checksum(campaigns["antibody"] / "3_Ranked" / "!_Ranked.csv") == before)
    check("and the interface says so", "were not touched" in text)

    def shortlist_second():
        form["picker"].value = 1
        form["status"].value = "shortlisted"
        form["notes"].value = "PI: second choice"
        form["save_review"]()
    text = drive("a second candidate can be shortlisted", shortlist_second)
    check("and the shortlist is shown back", "PI shortlist for this campaign" in text)

    text = drive("'build the review package' runs", form["package"])
    check("it reports the folder it wrote", "folder     :" in text)
    check("it says the original files were only copied",
          "copied, never modified" in text)
    check("it distinguishes model sequences from constructs",
          "expression-ready constructs" in text)

    def shortlist_only():
        form["shortlist_only"].value = True
        form["package"]()
    text = drive("'build the review package' for the shortlist only runs", shortlist_only)
    check("and packages fewer candidates", "candidates : 1" in text)
    form["shortlist_only"].value = False

    # -- no campaign loaded ------------------------------------------------ #
    saved_campaign, saved_id = platform.campaign, platform.campaign_id
    platform.campaign, platform.campaign_id, platform.records = None, "", []
    text = drive("with no campaign loaded, refreshing asks for one", form["refresh"])
    check("naming the section to use", "load a campaign in section 3 first" in text)
    drive("with no campaign loaded, showing a structure asks for one", form["show"])
    drive("with no campaign loaded, saving a review asks for one", form["save_review"])
    drive("with no campaign loaded, the package asks for one", form["package"])
    platform.campaign, platform.campaign_id = saved_campaign, saved_id


# --------------------------------------------------------------------------- #
# Feature 8 - nothing lived in a widget
# --------------------------------------------------------------------------- #

def run_restart(campaigns) -> None:
    print("\nFeature 8 - a fresh kernel finds everything again")
    second = ui.Platform()
    drive("a fresh Platform builds all four sections", second.interface)

    _columns, history = inspector.campaign_history()
    check("the campaign history survived", len(history) >= 3)
    check("every fixture campaign is still in it",
          {"scfv_fixture", "binder_fixture", "nothing_accepted"}
          <= {row["campaign"] for row in history})

    store = store_module.store()
    check("the target library survived", len(store.targets()) >= 2)
    check("the prepared target is still named",
          any(record["name"] == "notebook_test_target" for record in store.targets()))
    marked = store.shortlist()
    check("the shortlist survived", len(marked) >= 1)
    check("with its notes", any(row.get("notes") for row in marked))

    second.results_and_history()
    form = second._results_tab
    check("and the fresh picker offers the campaigns without anything being rerun",
          len(form["picker"].options) >= 3)

    def reload_campaign():
        for label, value in form["picker"].options:
            if "scfv_fixture" in label:
                form["picker"].value = value
                break
        form["load"]()
    drive("reopening a campaign after the restart", reload_campaign)
    second.binder_inspector()
    drive("and reading its candidates again", second._inspector_tab["refresh"])
    check("the review recorded before the restart is read back",
          second.records[0]["review"]["status"] in store_module.REVIEW_STATES
          and second.records[0]["review"]["notes"] != "")


def main() -> int:
    campaigns = write_campaign_fixtures()
    namespace = run_cells()
    if not namespace:
        print("\nRESULT: FAIL (the notebook's cells did not execute)")
        return 1

    # The setup cell reloaded the modules, so the scratch redirection has to be
    # put back before anything writes a campaign JSON.
    redirect_generated_configs()

    platform = namespace["PLATFORM"]
    run_target_and_design(platform)
    run_hpc_jobs(platform, [{"name": "notebook_test_target",
                             "target_path": str(EXAMPLE_TARGET), "chains": "A"}])
    run_results_and_history(platform, campaigns)
    run_binder_inspector(platform, campaigns)
    run_restart(campaigns)

    print()
    if FAILURES:
        print(f"RESULT: FAIL ({len(FAILURES)} step(s) failed)")
        for description in FAILURES:
            print(f"  - {description}")
        return 1
    print("RESULT: PASS - every cell and callback of all four sections ran")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
