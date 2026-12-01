"""Xu Lab BindCraft2 - the notebook's interface, as reviewable Python.

Features 3 (binder configuration), 6 (candidate review) and 8 (reliability and
usability), and the presentation half of every other feature.

Why the widgets live here and not in the notebook
-------------------------------------------------
A notebook cell is the worst place to keep an interface: it cannot be unit
tested, a diff of it is a diff of JSON, and a reviewer cannot read it. Worse, a
notebook that relies on *saved widget state* breaks in exactly the ways this
platform cannot afford - a kernel restart empties a dropdown, a re-run cell
resets a value to its default, and a second notebook opened on the same results
sees none of the first one's selections.

So the interface is a class. The notebook creates one `Platform`, which reads
the persistent store and the filesystem, and calls `interface()` to get the four
sections as a single tab widget. Every dropdown is populated by a function that
reads the store *now*; nothing is restored from a previous session's widget
state; and every tab has a Refresh that rebuilds its own controls. Restart the
kernel, re-run the cell, and the same targets, campaigns and reviews are there,
because they were never in the widgets to begin with.

The four sections
-----------------
  1. Target & Design   - find or import a target, validate it, preview it in 3D,
                         configure the binder, write the campaign JSON.
  2. HPC Jobs          - submit to the H200 through SLURM, watch jobs, read logs.
  3. Results & History - the persistent campaign history, load any campaign past
                         or present, the result tables, the audit, the export.
  4. Binder Inspector  - per candidate: where it binds, what to order, the 3D
                         complex, and this lab's own review of it.

What was deliberately removed
-----------------------------
The RCSB search box and the PDB-ID download button. The compute nodes cannot
reach the service, so those two routes failed on the machine that matters, and a
control that only works somewhere else is worse than no control. Every *local*
import route is still here: the offline library, an upload, a pasted sequence,
an absolute path on the cluster, and the shipped presets. The RCSB helpers
themselves remain in `xulab_hpc` and in `lab/scripts/prepare_target.py`, for
preparing a target on a machine that does have a network and copying it across.
"""

from __future__ import annotations

import io
import json
import os
import traceback
from pathlib import Path

import ipywidgets as widgets
from IPython.display import display

import xulab_hpc as hpc
import xulab_inspector as inspector
import xulab_library as library
import xulab_store as store_module

STYLE = {"description_width": "190px"}
WIDE = "680px"


def _wide(width: str = WIDE) -> widgets.Layout:
    """A fresh Layout each call: one Layout object belongs to one widget."""
    return widgets.Layout(width=width)


def _title(container, index: int, text: str) -> None:
    """Set an Accordion/Tab title on ipywidgets 7 and 8 alike."""
    try:
        container.set_title(index, text)
    except Exception:                                                 # noqa: BLE001
        titles = list(getattr(container, "titles", ()) or ())
        while len(titles) <= index:
            titles.append("")
        titles[index] = text
        try:
            container.titles = tuple(titles)
        except Exception:                                             # noqa: BLE001
            pass


def _section(label: str) -> widgets.HTML:
    return widgets.HTML(f"<hr style='margin:.6em 0'><b>{label}</b>")


def _note(text: str) -> widgets.HTML:
    return widgets.HTML(f"<div style='opacity:.75;font-size:90%;max-width:900px'>{text}</div>")


def _upload_items(upload) -> list[tuple]:
    """[(filename, bytes)] from a FileUpload, on ipywidgets 7 and 8 alike.

    Version 7 hands back a dict keyed by filename; version 8 a tuple of dicts
    each carrying its own name. Both shapes appear on this cluster depending on
    which environment Jupyter was started from, so both are read.
    """
    value = getattr(upload, "value", None)
    if isinstance(value, dict):
        return [(name, bytes(record["content"])) for name, record in value.items()]
    return [(record.get("name", "upload"), bytes(record["content"]))
            for record in (value or ())]


class Platform:
    """The whole interface, and the state the four sections share.

    State lives on this object rather than in module globals or widget values,
    so a re-run cell rebuilds the controls and keeps the research: the targets
    queued for a campaign, the campaign that is loaded, and the candidate being
    inspected are all re-derivable from the persistent store at any moment.
    """

    def __init__(self, autodiscover: bool = True):
        self.store = store_module.store(reset=True)
        # The campaign JSON being assembled.
        self.targets: list[dict] = []
        self.located: dict = {}
        self.config_path: Path | None = None
        self.settings: dict | None = None
        self.submission = None
        # The campaign being read.
        self.campaign: hpc.Campaign | None = None
        self.campaign_id: str = ""
        self.records: list[dict] = []
        self.export: dict | None = None
        self.startup: dict = {"discovered": {}, "problems": []}
        if autodiscover:
            self.rediscover()

    # ------------------------------------------------------------------ #
    # startup
    # ------------------------------------------------------------------ #

    def rediscover(self) -> dict:
        """Find and record every campaign folder already on disk.

        Run at startup, which is what makes a historical campaign - the PD-L1
        results among them - appear in the history without anything being
        rerun. Reading a folder is all this does; nothing in a results
        directory is written.
        """
        try:
            found = inspector.rediscover_campaigns()
        except Exception as failure:                                  # noqa: BLE001
            found = {"folders": 0, "registered": [], "problems":
                     [f"{type(failure).__name__}: {failure}"]}
        self.startup["discovered"] = found
        return found

    def environment_report(self) -> str:
        """What the setup cell prints: paths, dependencies, memory, library."""
        lines = ["=" * 78,
                 f"deployment    : {hpc.DEPLOYMENT}",
                 f"source tree   : {hpc.SOURCE_TREE}",
                 f"project root  : {hpc.PROJECT_ROOT}",
                 "=" * 78,
                 f"results root  : {hpc.RESULTS_ROOT}",
                 f"targets root  : {hpc.TARGETS_ROOT}",
                 f"prepared under: {library.prepared_root()}",
                 f"logs root     : {hpc.LOGS_ROOT}",
                 f"job registry  : {hpc.JOB_REGISTRY}",
                 f"interpreter   : {hpc.CONDA_PYTHON}",
                 f"launcher      : {hpc.SLURM_SCRIPT}",
                 f"source commit : {store_module.git_commit() or '(not a git checkout)'}",
                 ""]
        report = hpc.environment_report()
        width = max(len(name) for name, _, _ in report)
        for name, status, detail in report:
            lines.append(f"{status:11s} {name:<{width}}  {detail}")
        status, detail = hpc.imported_bindcraft_path()
        lines.append(f"{status:11s} {'bindcraft import origin':<{width}}  {detail}")

        lines += ["", "-" * 78, "persistent research memory", "-" * 78,
                  self.store.status.summary(), "", "-" * 78, "offline target library",
                  "-" * 78, library.library_summary(refresh=True)]

        found = self.startup.get("discovered") or {}
        lines += ["", "-" * 78, "campaigns already on disk", "-" * 78,
                  f"campaign folders found under the results root: {found.get('folders', 0)}"]
        for entry in (found.get("registered") or [])[:25]:
            lines.append(f"  {entry['name']:<34} {entry['accepted']:>4} accepted   "
                         f"{'newly recorded' if entry['new'] else 'already recorded'}")
        for problem in (found.get("problems") or [])[:10]:
            lines.append(f"  problem: {problem}")
        if found.get("folders"):
            lines.append("  These folders were read, not written. Reopening any of them in "
                         "section 3 needs no rerun.")

        blocking = [name for name, state, _ in report if state == "FAIL"]
        lines.append("")
        if blocking or status == "FAIL":
            lines += ["BLOCKED: fix the FAIL lines before submitting. Missing directories:",
                      f"  mkdir -p {hpc.PROJECT_ROOT}/{{results,logs,cache/jax,tmp,targets}}",
                      "and the full checklist is lab/scripts/hpc_preflight.sh on a login node."]
        else:
            lines.append("READY to configure a campaign. GPU use remains unproven until a job "
                         "runs and its own log says so.")
        return "\n".join(lines)

    # ------------------------------------------------------------------ #
    # the interface
    # ------------------------------------------------------------------ #

    def interface(self) -> widgets.Widget:
        """The four sections as one tab widget."""
        tabs = widgets.Tab(children=[self.target_and_design(), self.hpc_jobs(),
                                     self.results_and_history(), self.binder_inspector()])
        for index, text in enumerate(("1 - Target & Design", "2 - HPC Jobs",
                                      "3 - Results & History", "4 - Binder Inspector")):
            _title(tabs, index, text)
        return tabs

    # ================================================================== #
    # 1 - Target & Design
    # ================================================================== #

    def target_and_design(self) -> widgets.Widget:
        box = _wide
        source = widgets.Dropdown(
            options=["the offline target library", "upload a file", "paste a sequence",
                     "a file on the cluster", "a shipped BindCraft2 preset"],
            value="the offline target library", description="target from",
            style=STYLE, layout=box())

        search = widgets.Text(description="search the library", placeholder="part of a name, "
                              "a chain, a path - plain text, no service is contacted",
                              style=STYLE, layout=box())
        refresh_library = widgets.Button(description="Refresh Target Library",
                                         icon="refresh",
                                         layout=widgets.Layout(width="220px"))
        catalogue = widgets.Dropdown(options=[], description="library entry", style=STYLE,
                                     layout=box("900px"))
        read_catalogue = widgets.Button(description="read this entry", button_style="info",
                                        layout=widgets.Layout(width="190px"))
        upload = widgets.FileUpload(
            accept=".pdb,.ent,.cif,.mmcif,.fasta,.fa,.faa,.seq,.txt", multiple=False,
            description="choose a file", layout=widgets.Layout(width="260px"))
        read_upload = widgets.Button(description="read the upload", button_style="info",
                                     layout=widgets.Layout(width="190px"))
        pasted = widgets.Textarea(placeholder=">my_target\nMKTAYIAKQRQISFVKSHFSRQ...",
                                  description="sequence", style=STYLE,
                                  layout=widgets.Layout(width=WIDE, height="110px"))
        file_path = widgets.Text(description="file path", style=STYLE, layout=box(),
                                 placeholder=str(Path(hpc.TARGETS_ROOT) / "my_target.pdb"))
        read_path = widgets.Button(description="read this file", button_style="info",
                                   layout=widgets.Layout(width="190px"))
        preset = widgets.Dropdown(options=hpc.available_targets() or ["(none shipped)"],
                                  description="which preset", style=STYLE, layout=box())

        chain = widgets.Dropdown(options=[], description="target chain", style=STYLE,
                                 layout=box("760px"))
        name = widgets.Text(description="save as (target name)", style=STYLE, layout=box(),
                            placeholder="a descriptive name, e.g. hCD19_ECD_6AL5_chainA")
        first_residue = widgets.Text(description="keep from residue", style=STYLE, layout=box(),
                                     placeholder="empty = the first residue present")
        last_residue = widgets.Text(description="keep to residue", style=STYLE, layout=box(),
                                    placeholder="empty = the last present; use it to cut a tag")
        hotspots = widgets.Text(description="hotspots (optional)", style=STYLE, layout=box(),
                                placeholder="A162,A219-222 - in this file's own numbering")
        coldspots = widgets.Text(description="coldspots (optional)", style=STYLE, layout=box(),
                                 placeholder="A90-95")
        residue_picker = widgets.SelectMultiple(
            options=[], rows=10, description="or pick residues", style=STYLE,
            layout=widgets.Layout(width="360px"))
        add_hot = widgets.Button(description="-> hotspots", layout=widgets.Layout(width="130px"))
        add_cold = widgets.Button(description="-> coldspots", layout=widgets.Layout(width="130px"))
        validate = widgets.Button(description="validate this target", button_style="info",
                                  layout=widgets.Layout(width="210px"))
        preview = widgets.Button(description="3D preview", layout=widgets.Layout(width="150px"))
        save_target = widgets.Button(description="save to library & add", button_style="primary",
                                     layout=widgets.Layout(width="220px"))
        clear_targets = widgets.Button(description="remove queued targets",
                                       layout=widgets.Layout(width="200px"))
        target_out = widgets.Output()
        queued_out = widgets.Output()

        # -- binder configuration (Feature 3) ---------------------------- #
        campaign_name = widgets.Text(value="", description="campaign name", style=STYLE,
                                     layout=box(), placeholder="a name of your own, e.g. "
                                     "cd19_scfv_discovery")
        binder_type = widgets.Dropdown(options=list(hpc.BINDER_TYPES), value="scFv",
                                       description="binder modality", style=STYLE, layout=box())
        modality_note = _note("")
        shortest = widgets.BoundedIntText(value=60, min=1, max=2000, description="shortest binder",
                                          style=STYLE, layout=box("340px"))
        longest = widgets.BoundedIntText(value=100, min=1, max=2000, description="longest binder",
                                         style=STYLE, layout=box("340px"))
        copies = widgets.BoundedIntText(value=1, min=1, max=12, description="copies (oligomer)",
                                        style=STYLE, layout=box("340px"))
        final_designs = widgets.BoundedIntText(value=10, min=1, max=500,
                                               description="accepted designs wanted",
                                               style=STYLE, layout=box("340px"))
        trajectories = widgets.BoundedIntText(value=500, min=1, max=100000,
                                              description="max trajectories", style=STYLE,
                                              layout=box("340px"))
        workers = widgets.BoundedIntText(value=1, min=1, max=8, description="workers per GPU",
                                         style=STYLE, layout=box("340px"))
        properties = widgets.SelectMultiple(options=list(hpc.PROPERTY_OPTIONS), rows=8,
                                            description="extra properties", style=STYLE,
                                            layout=box())
        resume = widgets.Checkbox(value=True, indent=False,
                                  description="resume into the same folder if resubmitted")
        extra_json = widgets.Textarea(
            description="extra settings (JSON)", style=STYLE,
            layout=widgets.Layout(width=WIDE, height="80px"),
            placeholder='{} - merged last, for an upstream key this form does not expose')
        write = widgets.Button(description="write the campaign JSON", button_style="primary",
                               layout=widgets.Layout(width="230px"))
        written_out = widgets.Output()

        # ---------------------------------------------------------------- #
        # behaviour
        # ---------------------------------------------------------------- #

        def refill_catalogue(_=None, refresh: bool = False) -> None:
            found = library.library_options(search.value, refresh=refresh)
            options = found["options"] or [("(nothing in the library yet - import a file "
                                            "below, or point XULAB_TARGET_LIBRARY at a "
                                            "directory of structures)", None)]
            catalogue.options = options
            with target_out:
                target_out.clear_output(wait=True)
                print(library.library_summary(refresh=False))

        def on_source(_=None) -> None:
            showing = {
                "the offline target library": (search, refresh_library, catalogue,
                                               read_catalogue),
                "upload a file": (upload, read_upload),
                "paste a sequence": (pasted,),
                "a file on the cluster": (file_path, read_path),
                "a shipped BindCraft2 preset": (preset,),
            }[source.value]
            for widget in (search, refresh_library, catalogue, read_catalogue, upload,
                           read_upload, pasted, file_path, read_path, preset):
                widget.layout.display = None if widget in showing else "none"
            coordinates = source.value != "paste a sequence"
            for widget in (chain, first_residue, last_residue, residue_picker, add_hot,
                           add_cold, preview, validate):
                widget.layout.display = None if coordinates else "none"
            self.located.clear()
            chain.options = []
            residue_picker.options = []

        def describe(path, note: str = "", source_kind: str = "") -> None:
            """Validate a located file and fill the chain and residue controls."""
            report = library.validation_report(path, chain.value or "",
                                               hotspots.value, coldspots.value)
            self.located.update({"path": str(path), "report": report,
                                 "source_kind": source_kind or self.located.get("source_kind", "")})
            if note:
                print(note)
            print("\n".join(library.report_lines(report)))
            if report["format"] == "fasta":
                chain.options = []
                residue_picker.options = []
                return
            labels = [(f"{entry['chain']}  -  {entry['residue_count']} residues  "
                       f"{entry['first']}-{entry['last']}", entry["chain"])
                      for entry in report["chains"] if entry.get("polymer")]
            if len(labels) == 1:
                chain.options = labels
                chain.value = labels[0][1]
                print(f"\nchain {labels[0][1]} is the only polymer chain, so it is selected.")
            else:
                # A Dropdown selects its first option the instant options are
                # assigned, so an empty sentinel has to go first: otherwise the
                # form would choose a chain, and in a complex the longest chain
                # is usually the antibody rather than the antigen.
                chain.options = [("- choose the target chain -", "")] + labels
                chain.value = ""
                print("\nSeveral polymer chains: choose the target chain. Nothing is "
                      "pre-selected, because the longest chain is usually not the antigen.")
            refill_residues()

        def refill_residues(_=None) -> None:
            path = self.located.get("path")
            if not path or not chain.value:
                residue_picker.options = []
                return
            try:
                residue_picker.options = [
                    (label, f"{letter}{number}") for label, (letter, number)
                    in library.residue_choices(path, chain.value)]
            except Exception:                                         # noqa: BLE001
                residue_picker.options = []

        def guarded(function):
            """Run a callback inside the output area, never raising into the cell."""
            def wrapped(_=None):
                with target_out:
                    target_out.clear_output(wait=True)
                    try:
                        function()
                    except Exception as failure:                      # noqa: BLE001
                        print(f"{type(failure).__name__}: {failure}")
                        print("\nNothing was changed. The full traceback:")
                        traceback.print_exc()
            return wrapped

        def do_read_catalogue() -> None:
            chosen = catalogue.value
            if not chosen:
                print("the library is empty, so there is nothing to read")
                return
            if chosen["kind"] == "prepared":
                record = chosen["record"]
                print(f"prepared target {record['name']!r} from the library")
                print(f"  recorded       : {record.get('updated_at', '')}")
                print(f"  original file  : {record.get('source_path')}")
                print(f"  sha256         : {record.get('source_sha256', '')[:32]}")
                print(f"  prepared file  : {record.get('prepared_path')}")
                if record.get("tested"):
                    print(f"  used by a campaign: {record.get('tested_note') or 'yes'}")
                else:
                    print("  used by a campaign: NO - this target has never been through a "
                          "campaign, so nothing about it is validated")
                print()
                if not name.value.strip():
                    name.value = record["name"]
                for key, widget in (("hotspots", hotspots), ("coldspots", coldspots)):
                    if record.get(key) and not widget.value.strip():
                        widget.value = record[key]
                located = record.get("prepared_path") or record.get("source_path")
                self.located["record"] = record
                describe(located, note=f"reading {located}", source_kind="library record")
            else:
                self.located.pop("record", None)
                describe(chosen["path"], note=f"reading {chosen['path']}",
                         source_kind="library file")

        def do_read_upload() -> None:
            items = _upload_items(upload)
            if not items:
                print("choose a file first")
                return
            filename, content = items[0]
            stored = library.import_upload(filename, content)
            for problem in stored["problems"]:
                print(f"problem  : {problem}")
            if not stored["path"]:
                return
            self.located.pop("record", None)
            print("The uploaded bytes are stored unchanged; the single-chain target this "
                  "platform writes will be a separate file, so the original is never lost.")
            describe(stored["path"], note=f"stored unchanged at {stored['path']}",
                     source_kind="upload")

        def do_read_path() -> None:
            located = Path(file_path.value.strip()).expanduser()
            if not located.is_file():
                print(f"not a file on this machine: {located}")
                print("Check the path, or use the library dropdown above - it lists what is "
                      "actually there.")
                return
            self.located.pop("record", None)
            describe(located, source_kind="cluster path")

        def do_validate() -> None:
            path = self.located.get("path")
            if not path:
                print("read a target first")
                return
            describe(path, note="re-validated with the current chain and residue selection:")

        def do_preview() -> None:
            path = self.located.get("path")
            if not path:
                print("read a target first")
                return
            try:
                view, notes = library.preview_target(path, chain.value, hotspots.value,
                                                     coldspots.value)
            except RuntimeError as failure:
                print(failure)
                return
            for line in notes:
                print(f"  {line}")
            print("\nThe structure below is the file as it is. Nothing was renumbered, "
                  "modelled in or minimised.")
            view.show()

        def collect(box_widget):
            def handler(_=None):
                picked = [str(value) for value in residue_picker.value]
                if not picked:
                    with target_out:
                        target_out.clear_output(wait=True)
                        print("select one or more residues in the list first. The list only "
                              "holds residues that are actually present in the coordinates, "
                              "so a residue that is not modelled cannot be chosen.")
                    return
                current = [part for part in box_widget.value.replace(" ", "").split(",") if part]
                box_widget.value = ",".join(dict.fromkeys(current + picked))
            return handler

        def do_save_target() -> None:
            if source.value == "paste a sequence":
                saved = library.save_sequence_target(name.value or "pasted_target",
                                                     pasted.value, hotspots.value,
                                                     coldspots.value)
            elif source.value == "a shipped BindCraft2 preset":
                saved = library.save_preset_target(preset.value, hotspots.value, coldspots.value)
            else:
                path = self.located.get("path")
                if not path:
                    print("read a target first")
                    return
                if hpc.structure_format(path) == "fasta":
                    saved = library.save_sequence_target(
                        name.value or Path(path).stem, Path(path).read_text(encoding="utf-8",
                                                                            errors="replace"),
                        hotspots.value, coldspots.value, source_kind="uploaded FASTA")
                else:
                    if not chain.value:
                        print("choose the target chain first - this step does not guess, "
                              "because in a complex the longest chain is usually not the antigen")
                        return
                    record = self.located.get("record") or {}
                    provenance = [line for line in
                                  str(record.get("provenance") or "").splitlines() if line]
                    saved = library.save_prepared_target(
                        path, chain=chain.value, name=name.value.strip(),
                        first=_optional_int(first_residue), last=_optional_int(last_residue),
                        hotspots=hotspots.value, coldspots=coldspots.value,
                        source_kind=self.located.get("source_kind") or "cluster path",
                        provenance=provenance)
            for problem in saved["problems"]:
                print(f"problem  : {problem}")
            if not saved.get("record"):
                print("nothing was saved and no target was queued")
                return
            record = saved["record"]
            if saved.get("duplicate"):
                print(f"This exact selection was already in the library as "
                      f"{saved['duplicate']['name']!r}; its record was updated rather than a "
                      "second copy added.")
            print(f"saved to the library : {record['name']}")
            print(f"  prepared file      : {record.get('prepared_path')}")
            print(f"  original kept at   : {record.get('source_path')}")
            print(f"  sha256 (original)  : {record.get('source_sha256', '')[:32]}")
            print(f"  residues           : {record.get('residue_count')}")
            print(f"  used by a campaign : NO - saving a target is not testing it")
            print("  numbering          : the source file's author numbering, unchanged")
            entry = saved["entry"]
            self.targets.append(entry)
            print(f"\nqueued for the campaign JSON: {json.dumps(entry)}")
            refill_catalogue(refresh=True)
            show_queued()

        def show_queued() -> None:
            with queued_out:
                queued_out.clear_output(wait=True)
                if not self.targets:
                    print("no target queued for a campaign yet")
                    return
                print(f"{len(self.targets)} target(s) queued "
                      "(several make it a multi-target campaign):")
                for index, entry in enumerate(self.targets, start=1):
                    print(f"  {index}. {json.dumps(entry)}")

        def do_clear(_=None) -> None:
            self.targets.clear()
            self.located.clear()
            show_queued()
            with target_out:
                target_out.clear_output(wait=True)
                print("The queue is empty. Nothing was removed from the library and no file "
                      "was deleted: a queued target is only a line in the campaign JSON.")

        # -- Feature 3: only show what the modality actually uses --------- #
        def on_type(_=None) -> None:
            modality = hpc.BINDER_TYPES[binder_type.value]
            scaffolded = modality in hpc.SCAFFOLDED_TYPES
            for widget in (shortest, longest):
                widget.layout.display = "none" if scaffolded else None
            copies.layout.display = None if modality == "homo_oligomer" else "none"
            preset_lengths = hpc.modality_lengths(modality)
            if preset_lengths and not scaffolded:
                shortest.value, longest.value = int(preset_lengths[0]), int(preset_lengths[1])
            if scaffolded:
                message = (f"<b>{binder_type.value}</b> is a scaffolded format: it is designed "
                           f"onto <code>scaffolds/{modality}.cif</code> and the loops it may "
                           "redesign come from <code>settings/modality/"
                           f"{modality}.json</code>. The scaffold decides the domain lengths, "
                           "so the length boxes are hidden rather than ignored silently.")
            elif modality == "homo_oligomer":
                message = ("A <b>homo-oligomer</b> designs one chain and assembles several "
                           "identical copies of it, so the copy count is shown and the length "
                           "applies to one chain.")
            else:
                message = (f"<b>{binder_type.value}</b> designs a chain de novo between the "
                           "lengths below. The defaults come from "
                           f"<code>settings/modality/{modality}.json</code>, which is upstream's "
                           "own preset for this format.")
            modality_note.value = (
                f"<div style='opacity:.8;font-size:90%;max-width:900px'>{message} Every "
                "acceptance filter, loss and CDR span comes from that preset and stays "
                "enabled: this platform offers no way to switch the filters off, because a "
                "campaign without them produces numbers that mean nothing.</div>")

        def do_write(_=None) -> None:
            with written_out:
                written_out.clear_output(wait=True)
                if not self.targets:
                    print("queue a target above first")
                    return
                try:
                    extra = json.loads(extra_json.value) if extra_json.value.strip() else {}
                    if not isinstance(extra, dict):
                        raise ValueError("the extra settings must be a JSON object")
                except ValueError as failure:
                    print(f"the extra settings are not valid JSON: {failure}")
                    return
                if resume.value:
                    extra.setdefault("resume", True)
                try:
                    self.settings = hpc.build_campaign_settings(
                        campaign_name=campaign_name.value or "campaign",
                        targets=self.targets,
                        modality=hpc.BINDER_TYPES[binder_type.value],
                        properties=[hpc.PROPERTY_OPTIONS[label] for label in properties.value],
                        binder_lengths=(shortest.value, longest.value),
                        number_of_final_designs=final_designs.value,
                        max_trajectories=trajectories.value,
                        workers_per_gpu=workers.value, copies=copies.value, extra=extra)
                except Exception as failure:                          # noqa: BLE001
                    print(f"not written: {type(failure).__name__}: {failure}")
                    return

                # Feature 4: refuse to aim a new campaign at an occupied folder.
                collision = self.store.would_overwrite(self.settings["project_folder"])
                if collision["claimed"] and not resume.value:
                    print("REFUSED: that results directory is already in use.")
                    for reason in collision["reasons"]:
                        print(f"  {reason}")
                    print("\nNothing was written. Either change the campaign name, or tick "
                          "'resume into the same folder' if you mean to continue that very "
                          "campaign - which is the only case where writing into an existing "
                          "results directory is correct.")
                    return
                try:
                    self.config_path = hpc.write_campaign_config(self.settings)
                except OSError as failure:
                    print(f"not written: {failure}")
                    return
                print(f"deployment      : {hpc.DEPLOYMENT}")
                print(f"settings written: {self.config_path}")
                print(f"results will go : {self.settings['project_folder']}")
                if collision["claimed"]:
                    print("\nNOTE: that directory already holds a campaign, and 'resume' is on, "
                          "so this submission will continue it rather than start fresh:")
                    for reason in collision["reasons"]:
                        print(f"  {reason}")
                print()
                print(json.dumps(self.settings, indent=2))
                print("\nAcceptance filters come from the presets and are left enabled.")
                if hpc.BINDER_TYPES[binder_type.value] in hpc.SCAFFOLDED_TYPES:
                    print(f"The {binder_type.value} scaffold decides the domain lengths; the "
                          "length boxes are not part of this file.")

        source.observe(on_source, names="value")
        chain.observe(refill_residues, names="value")
        search.observe(lambda change: refill_catalogue(), names="value")
        refresh_library.on_click(guarded(lambda: refill_catalogue(refresh=True)))
        read_catalogue.on_click(guarded(do_read_catalogue))
        read_upload.on_click(guarded(do_read_upload))
        read_path.on_click(guarded(do_read_path))
        validate.on_click(guarded(do_validate))
        preview.on_click(guarded(do_preview))
        add_hot.on_click(collect(hotspots))
        add_cold.on_click(collect(coldspots))
        save_target.on_click(guarded(do_save_target))
        clear_targets.on_click(do_clear)
        binder_type.observe(on_type, names="value")
        write.on_click(do_write)

        # The controls are populated from the store and the filesystem now, not
        # restored from a previous session: this is the whole of Feature 8.
        on_source()
        on_type()
        refill_catalogue()
        show_queued()
        self._target_tab = {
            "source": source, "search": search, "catalogue": catalogue, "chain": chain,
            "name": name, "hotspots": hotspots, "coldspots": coldspots, "pasted": pasted,
            "file_path": file_path, "preset": preset, "upload": upload,
            "first_residue": first_residue, "last_residue": last_residue,
            "residue_picker": residue_picker, "campaign_name": campaign_name,
            "binder_type": binder_type, "shortest": shortest, "longest": longest,
            "copies": copies, "properties": properties, "final_designs": final_designs,
            "trajectories": trajectories, "workers": workers, "resume": resume,
            "extra_json": extra_json,
            "on_source": on_source, "on_type": on_type, "refill_catalogue": refill_catalogue,
            "read_catalogue": guarded(do_read_catalogue), "read_upload": guarded(do_read_upload),
            "read_path": guarded(do_read_path), "validate": guarded(do_validate),
            "preview": guarded(do_preview), "save_target": guarded(do_save_target),
            "clear": do_clear, "write": do_write, "collect_hot": collect(hotspots),
            "collect_cold": collect(coldspots),
        }

        find = widgets.VBox([
            _note("Six ways to name a target, all of them local. <b>The RCSB search box and "
                  "the PDB-ID download are gone</b>: the compute nodes cannot reach the "
                  "service, so those routes failed on the machine this runs on. To use a PDB "
                  "entry, prepare it on a machine with a network - <code>python "
                  "lab/scripts/prepare_target.py --entry 6AL5 --chain A</code> - and copy the "
                  "file into a library directory or upload it here."),
            source, search, refresh_library, catalogue, read_catalogue,
            upload, read_upload, pasted, file_path, read_path, preset])

        validate_box = widgets.VBox([
            _note("Everything known about the target before a GPU is spent on it: the chains "
                  "and their identities, the sequence, the residue range and numbering, the "
                  "unmodelled loops, the non-protein atoms, the declared modifications, your "
                  "hotspots and coldspots, and the limitations the structure carries. "
                  "<b>Nothing is renumbered and the structure is never altered.</b>"),
            chain, first_residue, last_residue, hotspots, coldspots,
            _note("Clicking a residue in the 3D view cannot be made reliable in classic "
                  "Jupyter - it needs a widget comm, which is the thing this interface "
                  "deliberately does not depend on. So pick residues from the validated list "
                  "below instead: it holds only residues actually present in the coordinates, "
                  "so an unmodelled residue cannot be chosen by mistake. The 3D preview then "
                  "highlights exactly what you picked."),
            widgets.HBox([residue_picker, widgets.VBox([add_hot, add_cold])]),
            widgets.HBox([validate, preview]), name,
            widgets.HBox([save_target, clear_targets]), queued_out])

        configure = widgets.VBox([
            _note("Every binder format BindCraft2 supports, read from "
                  "<code>settings/modality/</code> - none of them invented here. Only the "
                  "settings that are meaningful for the chosen format are shown."),
            campaign_name, binder_type, modality_note, shortest, longest, copies,
            final_designs, trajectories, workers,
            _note("<code>max trajectories</code> is the work budget; <code>accepted designs "
                  "wanted</code> is when the campaign may stop early because it has enough. A "
                  "short campaign can legitimately accept nothing."),
            write, written_out])

        advanced = widgets.VBox([
            _note("Nothing here was removed from the platform - it is moved, so the common "
                  "path is readable. These are upstream's own property presets from "
                  "<code>settings/property/</code>."),
            properties, resume, extra_json])

        sections = widgets.Accordion(children=[find, validate_box, configure, advanced])
        for index, text in enumerate(("1. Find or import a target",
                                      "2. Validate, preview and save the target",
                                      "3. Binder and campaign settings",
                                      "Advanced design settings")):
            _title(sections, index, text)
        sections.selected_index = 0
        return widgets.VBox([sections, _section("target report"), target_out])

    # ================================================================== #
    # 2 - HPC Jobs
    # ================================================================== #

    def hpc_jobs(self) -> widgets.Widget:
        account = widgets.Text(description="SLURM account (if any)", style=STYLE,
                               layout=_wide("760px"),
                               placeholder="leave empty unless your site requires one")
        af2 = widgets.Text(description="AlphaFold params dir", style=STYLE,
                           value=str(hpc.alphafold_parameters()[0] or ""),
                           layout=_wide("760px"),
                           placeholder="directory holding params_<model>.npz")
        node = widgets.Text(description="node (optional)", style=STYLE, layout=_wide("760px"),
                            placeholder="empty = the launcher's pinned cmri-gpu05")
        dry_run = widgets.Checkbox(value=True, indent=False,
                                   description="dry run (print the command, submit nothing)")
        submit = widgets.Button(description="submit to H200", button_style="danger",
                                layout=widgets.Layout(width="200px"))
        submit_out = widgets.Output()

        job_box = widgets.Text(description="job id (optional)", style=STYLE, layout=_wide(),
                               placeholder="leave empty for the newest recorded job")
        lines = widgets.BoundedIntText(value=40, min=5, max=500, description="log lines",
                                       style=STYLE, layout=_wide("340px"))
        refresh = widgets.Button(description="refresh status", button_style="primary",
                                 layout=widgets.Layout(width="180px"))
        show_log = widgets.Button(description="show log tail",
                                  layout=widgets.Layout(width="180px"))
        sync = widgets.Button(description="sync into history",
                              layout=widgets.Layout(width="180px"))
        cancel = widgets.Button(description="cancel this job", button_style="warning",
                                layout=widgets.Layout(width="180px"))
        state_out = widgets.Output()

        def current_job() -> str:
            typed = job_box.value.strip()
            if typed:
                return typed
            if self.submission is not None and self.submission.job_id:
                return self.submission.job_id
            recorded = hpc.read_registry()
            return recorded[-1]["job_id"] if recorded else ""

        def do_submit(_=None) -> None:
            with submit_out:
                submit_out.clear_output(wait=True)
                if self.config_path is None:
                    print("write a campaign JSON in section 1 first.")
                    print("Nothing was submitted.")
                    return
                # The last line of defence against a development kernel aimed at
                # production storage. The paths come from XULAB_*, so this cannot
                # happen by accident, but an expensive irreversible action gets a
                # check rather than a comment.
                settings = self.settings or {}
                destination = str(settings.get("project_folder") or "")
                production = "/project/yli4/ypan/bindcraft"
                if (destination.startswith(production)
                        and not str(hpc.PROJECT_ROOT).startswith(production)):
                    print("REFUSED: the campaign JSON points into the production project tree")
                    print(f"  campaign writes to : {destination}")
                    print(f"  this kernel's root : {hpc.PROJECT_ROOT}")
                    print("Rewrite the JSON in section 1 so it is built from this deployment's "
                          "own results root. Nothing was submitted.")
                    return
                collision = self.store.would_overwrite(destination)
                if collision["claimed"] and not settings.get("resume"):
                    print("REFUSED: that results directory is already in use and this campaign "
                          "is not a resume.")
                    for reason in collision["reasons"]:
                        print(f"  {reason}")
                    print("Nothing was submitted.")
                    return

                self.submission = hpc.submit_campaign(
                    self.config_path, account=account.value, af2_parameters=af2.value.strip(),
                    nodelist=node.value.strip(), dry_run=dry_run.value)
                print("command :", " ".join(self.submission.command))
                print("message :", self.submission.message)
                if not self.submission.job_id:
                    print("\nNothing was submitted. Nothing here claims a GPU ran.")
                    if dry_run.value:
                        print("Untick 'dry run' to submit for real.")
                    return
                print("job id  :", self.submission.job_id)
                print("stdout  :", self.submission.log_out)
                print("stderr  :", self.submission.log_err)
                print("results :", self.submission.project_folder)

                # Feature 4: the submission goes into the persistent memory now,
                # with the commit and the configuration it actually ran with.
                stored = self.store.save_campaign({
                    "name": settings.get("campaign_name", ""),
                    "target_name": (self.targets[0].get("name") if self.targets else ""),
                    "target_path": (self.targets[0].get("target_path") if self.targets else ""),
                    "target_sha256": store_module.checksum(
                        self.targets[0].get("target_path")) if self.targets else "",
                    "modality": ",".join(settings.get("modality") or []),
                    "config": settings, "config_path": str(self.config_path),
                    "git_commit": store_module.git_commit(),
                    "slurm_job_id": self.submission.job_id,
                    "submitted_at": self.submission.submitted_at,
                    "status": "SUBMITTED", "results_dir": destination,
                    "source_tree": str(hpc.SOURCE_TREE),
                    "project_root": str(hpc.PROJECT_ROOT), "discovered": 0})
                self.campaign_id = stored.get("campaign_id", "")
                print(f"\nrecorded in the research memory as campaign "
                      f"{self.campaign_id[:8]} (commit "
                      f"{(stored.get('git_commit') or 'unknown')[:12]})")
                for problem in stored.get("problems", []):
                    print(f"  problem: {problem}")
                for entry in self.targets:
                    record = self.store.target_by_name(str(entry.get("name") or ""))
                    if record:
                        self.store.mark_target_tested(
                            record["target_id"],
                            f"campaign {settings.get('campaign_name')} job "
                            f"{self.submission.job_id} submitted "
                            f"{self.submission.submitted_at}")
                print("\nThe campaign now runs in the batch job. Closing this notebook does "
                      "not stop it. Whether a GPU was used is proven only by the job's own log.")

        def do_refresh(_=None) -> None:
            with state_out:
                state_out.clear_output(wait=True)
                records = hpc.tracked_jobs()
                if not records:
                    print(f"no job recorded in {hpc.JOB_REGISTRY}")
                else:
                    for record in records:
                        status = record.get("status", {})
                        print(f"{record.get('job_id', '?'):>10}  "
                              f"{record.get('campaign', '?'):<28} "
                              f"{status.get('state', '?'):<12} {status.get('elapsed', '')} "
                              f"{status.get('exit_code', status.get('reason', ''))}")
                        print(f"            {record.get('project_folder', '')}")
                print("\nThe log is the only place that proves a campaign ran on a GPU: look "
                      "for 'xulab-bc2: jax ... backend=gpu' and 'xulab-gpu: verdict'.")

        def do_log(_=None) -> None:
            with state_out:
                state_out.clear_output(wait=True)
                job = current_job()
                if not job:
                    print("no job id given and none recorded yet")
                    return
                print(hpc.log_tail(job, lines=lines.value))

        def do_sync(_=None) -> None:
            with state_out:
                state_out.clear_output(wait=True)
                summary = inspector.sync_job_statuses()
                print(f"campaigns with a job id checked: {summary['checked']}")
                for entry in summary["updated"]:
                    print(f"  {entry['name']:<30} job {entry['job']:<10} {entry['state']:<12} "
                          f"accepted={entry.get('accepted', '?')}")
                if not summary["updated"]:
                    print("  nothing updated. A kernel that can reach neither squeue nor sacct "
                          "leaves the recorded status alone rather than overwriting it with "
                          "UNKNOWN.")
                for problem in summary["problems"]:
                    print(f"  problem: {problem}")

        def do_cancel(_=None) -> None:
            with state_out:
                state_out.clear_output(wait=True)
                job = current_job()
                print(hpc.cancel_job(job) if job else "no job id to cancel")

        submit.on_click(do_submit)
        refresh.on_click(do_refresh)
        show_log.on_click(do_log)
        sync.on_click(do_sync)
        cancel.on_click(do_cancel)
        do_refresh()

        self._jobs_tab = {"account": account, "af2": af2, "node": node, "dry_run": dry_run,
                          "job_box": job_box, "lines": lines, "submit": do_submit,
                          "refresh": do_refresh, "log": do_log, "sync": do_sync,
                          "cancel": do_cancel}

        return widgets.VBox([
            _note("This calls <code>sbatch lab/slurm/run_bindcraft_h200.slurm "
                  "&lt;settings.json&gt;</code> - partition <code>gpu</code>, "
                  "<code>--gres=gpu:h200:1</code>, 8 CPUs, 64 GB, 08:00:00, pinned to "
                  "<code>cmri-gpu05</code>: the configuration job 1015050 completed on. The "
                  "launcher is unchanged. <b>Dry run is on by default</b>, because an H200 "
                  "allocation is expensive and this platform never starts one on its own."),
            account, af2, node, dry_run, submit, submit_out,
            _section("jobs"),
            _note("<code>squeue</code> while the job is queued or running, <code>sacct</code> "
                  "once it has finished. 'sync into history' writes each job's current state "
                  "into the persistent campaign history, so section 3 shows it after a "
                  "kernel restart."),
            job_box, lines,
            widgets.HBox([refresh, show_log, sync, cancel]), state_out])

    # ================================================================== #
    # 3 - Results & History
    # ================================================================== #

    def results_and_history(self) -> widgets.Widget:
        search = widgets.Text(description="search history", style=STYLE, layout=_wide(),
                              placeholder="a campaign name, a target, a job id, a status")
        rediscover = widgets.Button(description="rescan results & refresh", icon="refresh",
                                    layout=widgets.Layout(width="240px"))
        history_out = widgets.Output()

        picker = widgets.Dropdown(options=[], description="campaign", style=STYLE,
                                  layout=_wide("900px"))
        elsewhere = widgets.Text(description="or a full path", style=STYLE, layout=_wide("900px"),
                                 placeholder=str(Path(hpc.RESULTS_ROOT) / "<campaign>"))
        rows = widgets.BoundedIntText(value=20, min=1, max=500, description="rows to show",
                                      style=STYLE, layout=_wide("340px"))
        load = widgets.Button(description="load this campaign", button_style="primary",
                              layout=widgets.Layout(width="210px"))
        results_out = widgets.Output()

        log_pattern = widgets.Text(description="log pattern", style=STYLE, layout=_wide("760px"),
                                   value=str(Path(hpc.LOGS_ROOT) / "xulab_bc2_*.out"))
        audit = widgets.Button(description="run the validator", button_style="info",
                               layout=widgets.Layout(width="200px"))
        limit = widgets.BoundedIntText(value=20, min=1, max=500, description="designs to export",
                                       style=STYLE, layout=_wide("340px"))
        export = widgets.Button(description="export results (classic)",
                                layout=widgets.Layout(width="220px"))
        audit_out = widgets.Output()

        def refill_history(_=None, rescan: bool = False) -> None:
            if rescan:
                self.rediscover()
            columns, history = inspector.campaign_history(search.value)
            labels = []
            for row in history:
                labels.append((f"{row['campaign']:<28} {row['modality'] or '-':<10} "
                               f"{row['accepted']:>3} accepted  {row['status'] or '-':<14} "
                               f"{row['results directory']}",
                               row["_campaign_id"]))
            # Any folder on disk that is somehow not in the history is still
            # offered, so a campaign can never become unreachable because a
            # record is missing. "Known" is measured against the *whole*
            # history, not the filtered view: otherwise a search would hide a
            # campaign from the history half and then re-offer the same folder
            # as an unrecorded one, which reads as a database fault.
            known = {Path(row["results directory"])
                     for row in inspector.campaign_history()[1]}
            for folder in hpc.campaign_folders():
                if folder not in known:
                    labels.append((f"{folder.name:<28} (on disk, not in the history)",
                                   f"path:{folder}"))
            picker.options = labels or [("(no campaign found under the results root)", None)]
            with history_out:
                history_out.clear_output(wait=True)
                if not history:
                    print(f"No campaign recorded yet, and no campaign folder found under "
                          f"{hpc.RESULTS_ROOT}.")
                    if not self.store.status.opened:
                        print("\nThe research memory is unavailable, which is why the history "
                              "is empty rather than merely short:")
                        print(self.store.status.summary())
                    return
                print(f"{len(history)} campaign(s) in the persistent history "
                      f"({hpc.PROJECT_ROOT}):\n")
                display(hpc.as_frame(columns, history, columns))
                print("\nThis history is read from the research memory on project storage, not "
                      "from widget state, so it survives a kernel restart, a new notebook and "
                      "a source-tree replacement. 'rescan' re-reads the results root; folders "
                      "are read and never written.")

        def do_load(_=None) -> None:
            with results_out:
                results_out.clear_output(wait=True)
                chosen = elsewhere.value.strip()
                if chosen:
                    folder, self.campaign_id = Path(chosen), ""
                    record = self.store.campaign_by_results_dir(str(folder))
                    self.campaign_id = record.get("campaign_id", "")
                elif isinstance(picker.value, str) and picker.value.startswith("path:"):
                    folder = Path(picker.value[5:])
                    self.campaign_id = ""
                elif picker.value:
                    record = self.store.campaign(picker.value)
                    folder = Path(record.get("results_dir") or "")
                    self.campaign_id = record.get("campaign_id", "")
                else:
                    print("there is no campaign to load. Use 'rescan results & refresh', or "
                          "type a full path.")
                    return
                try:
                    self.campaign = hpc.load_campaign(folder)
                except FileNotFoundError as failure:
                    print(f"{failure}")
                    print("\nThe history records this campaign but its folder is not where it "
                          "was. Nothing was changed: the record is kept so the campaign can be "
                          "found again if the storage returns.")
                    return
                # Reading a campaign re-indexes it, so a campaign that has
                # produced more designs since it was last opened is up to date -
                # and a campaign opened by path alone gets a record.
                outcome = inspector.register_campaign(folder, discovered=not self.campaign_id)
                if outcome["campaign"]:
                    self.campaign_id = outcome["campaign"].get("campaign_id",
                                                               self.campaign_id)
                self.records = []

                print(self.campaign.summary())
                print(f"\ncampaign id in the research memory: {self.campaign_id[:8] or '(none)'}")
                record = self.store.campaign(self.campaign_id) if self.campaign_id else {}
                if record:
                    for label, key in (("modality", "modality"), ("target", "target_name"),
                                       ("SLURM job", "slurm_job_id"), ("status", "status"),
                                       ("submitted", "submitted_at"),
                                       ("source commit", "git_commit"),
                                       ("deployment", "deployment")):
                        if record.get(key):
                            print(f"  {label:<14}: {record[key]}")
                    shortlisted = len(self.store.shortlist(self.campaign_id))
                    print(f"  {'shortlisted':<14}: {shortlisted} candidate(s) marked by this lab")
                if self.campaign.ranked:
                    print("\nAccepted designs, best first:")
                    display(hpc.ranked_view(self.campaign, rows.value))
                if self.campaign.candidates:
                    print("\nScored candidates:")
                    display(hpc.candidate_view(self.campaign, rows.value))
                    counts = hpc.rejection_counts(self.campaign)
                    if counts:
                        print("rejected most often by:")
                        for reason, count in list(counts.items())[:10]:
                            print(f"  {count:>5}  {reason}")
                        print("('not measured' is a missing reading, not a low score)")
                if self.campaign.attempts:
                    print("\nTrajectory attempts (blank 'terminated' means gradient design "
                          "completed):")
                    display(hpc.attempt_view(self.campaign, rows.value))
                if self.campaign.metadata:
                    print(f"\ncampaign_metadata.json keys: {list(self.campaign.metadata)[:10]}")
                print("\nSection 4 (Binder Inspector) now works on this campaign. Press "
                      "'refresh candidates' there.")
                refill_history()

        def do_audit(_=None) -> None:
            with audit_out:
                audit_out.clear_output(wait=True)
                if self.campaign is None:
                    print("load a campaign first")
                    return
                destination = (Path(self.export["folder"]) / "validation_report.md"
                               if self.export else "")
                status, report = hpc.validate_campaign(
                    self.campaign.folder, log_glob=log_pattern.value,
                    report_path=str(destination) if destination else "")
                print(report)
                print(f"validator exit status {status} (0 = nothing failed, 1 = at least one "
                      "FAIL, 2 = folder unreadable)")
                if destination:
                    print(f"report written to {destination}")

        def do_export(_=None) -> None:
            with audit_out:
                audit_out.clear_output(wait=True)
                if self.campaign is None:
                    print("load a campaign first")
                    return
                self.export = hpc.export_campaign(self.campaign, limit=limit.value)
                print(f"folder    : {self.export['folder']}")
                print(f"files     : {len(self.export['files'])}")
                print(f"sequences : {self.export['sequences']} FASTA record(s)")
                if self.export.get("zip"):
                    print(f"zip       : {self.export['zip']}  "
                          f"({self.export.get('zip_bytes', 0) / 1e6:.1f} MB)")
                for filename in sorted(set(self.export["files"]))[:40]:
                    print("   ", filename)
                print("\nThis is the original export: the binder FASTA, the CSVs, the metadata "
                      "and the accepted .cif files. The richer package for a wet-lab colleague "
                      "is in section 4.")
                print(f"  scp <user>@<hpc-host>:"
                      f"{self.export.get('zip') or self.export['folder']} .")

        search.observe(lambda change: refill_history(), names="value")
        rediscover.on_click(lambda _=None: refill_history(rescan=True))
        load.on_click(do_load)
        audit.on_click(do_audit)
        export.on_click(do_export)
        refill_history()

        self._results_tab = {"search": search, "picker": picker, "elsewhere": elsewhere,
                             "rows": rows, "limit": limit, "log_pattern": log_pattern,
                             "refill_history": refill_history, "load": do_load,
                             "audit": do_audit, "export": do_export}

        return widgets.VBox([
            _note("The persistent research history, on project storage. Every campaign ever "
                  "submitted or found on disk is here, with its target, modality, job, status, "
                  "counts and source commit - after a kernel restart, in a new notebook, and "
                  "after the source tree is replaced. Historical results, including the PD-L1 "
                  "campaigns, are read here without rerunning anything."),
            search, rediscover, history_out,
            _section("open a campaign"), picker, elsewhere, rows, load, results_out,
            _section("audit and export"),
            _note("<code>lab/scripts/validate_outputs.py</code>, the same read-only validator "
                  "used outside the notebook. It grants Level A only on explicit JAX GPU "
                  "evidence plus a clean exit, and Level B only when every accepted design has "
                  "a sequence and a structure. Zero accepted designs is NOT ACHIEVED, which is "
                  "not a failure."),
            log_pattern, limit, widgets.HBox([audit, export]), audit_out])

    # ================================================================== #
    # 4 - Binder Inspector
    # ================================================================== #

    def binder_inspector(self) -> widgets.Widget:
        mode = widgets.ToggleButtons(options=["Individual View", "Compare View"],
                                     value="Individual View", description="view",
                                     style={"description_width": "190px"})
        how_many = widgets.BoundedIntText(value=4, min=1, max=10, description="how many (compare)",
                                          style=STYLE, layout=_wide("340px"))
        count = widgets.BoundedIntText(value=10, min=1, max=50, description="candidates to read",
                                       style=STYLE, layout=_wide("340px"))
        modality_override = widgets.Text(description="modality (optional)", style=STYLE,
                                         layout=_wide("760px"),
                                         placeholder="read from the campaign; e.g. scFv to force it")
        refresh = widgets.Button(description="refresh candidates", icon="refresh",
                                 button_style="primary",
                                 layout=widgets.Layout(width="210px"))
        picker = widgets.Dropdown(options=[], description="candidate", style=STYLE,
                                  layout=_wide("760px"))
        previous = widgets.Button(description="< Previous", layout=widgets.Layout(width="140px"))
        following = widgets.Button(description="Next >", layout=widgets.Layout(width="140px"))
        colour_by = widgets.Dropdown(options=["chain", "pLDDT"], description="colour by",
                                     style=STYLE, layout=_wide("340px"))
        highlight = widgets.SelectMultiple(options=["epitope", "paratope", "CDRs"],
                                           value=("epitope",), rows=3,
                                           description="highlight", style=STYLE,
                                           layout=_wide("340px"))
        show = widgets.Button(description="show the 3D complex", button_style="primary",
                              layout=widgets.Layout(width="220px"))
        detail_out = widgets.Output()
        view_out = widgets.Output()

        fasta_box = widgets.Textarea(description="FASTA (select and copy)", style=STYLE,
                                     layout=widgets.Layout(width="900px", height="150px"))
        download = widgets.Button(description="write FASTA to a file",
                                  layout=widgets.Layout(width="220px"))
        fasta_out = widgets.Output()

        status = widgets.Dropdown(options=list(store_module.REVIEW_STATES),
                                  value=store_module.DEFAULT_REVIEW_STATE,
                                  description="review state", style=STYLE, layout=_wide("520px"))
        notes = widgets.Textarea(description="PI / reviewer notes", style=STYLE,
                                 layout=widgets.Layout(width="900px", height="110px"),
                                 placeholder="free text, saved to the research memory and never "
                                             "written into the campaign's own files")
        reviewer = widgets.Text(description="reviewer", style=STYLE, layout=_wide("420px"),
                                placeholder="who is recording this")
        save_review = widgets.Button(description="save this review", button_style="success",
                                     layout=widgets.Layout(width="200px"))
        shortlist_only = widgets.Checkbox(value=False, indent=False,
                                          description="package shortlisted candidates only")
        package = widgets.Button(description="build the review package",
                                 button_style="primary",
                                 layout=widgets.Layout(width="230px"))
        review_out = widgets.Output()

        def on_mode(_=None) -> None:
            individual = mode.value == "Individual View"
            for widget in (picker, previous, following, highlight):
                widget.layout.display = None if individual else "none"
            how_many.layout.display = "none" if individual else None

        def do_refresh(_=None) -> None:
            with detail_out:
                detail_out.clear_output(wait=True)
                if self.campaign is None:
                    print("load a campaign in section 3 first.")
                    return
                self.records = inspector.candidate_records(
                    self.campaign, limit=count.value,
                    modality=modality_override.value.strip(),
                    campaign_id=self.campaign_id)
                if not self.records:
                    picker.options = [("(nothing accepted in this campaign)", None)]
                    print(f"No accepted design in {self.campaign.folder}.")
                    print("For a short campaign that is an ordinary result, not a failure. "
                          "Section 3 shows the candidates and the filters that rejected them.")
                    print("Nothing was substituted to fill a list.")
                    return
                picker.options = [
                    (f"rank {record['identity']['rank']:<4} {record['identity']['design']}"
                     f"   [{record['review']['status']}]", index)
                    for index, record in enumerate(self.records)]
                picker.value = 0
                print(f"{len(self.records)} accepted candidate(s) read from "
                      f"{self.campaign.folder.name}, in the pipeline's own ranking order.")
                counts = self.store.review_counts(self.campaign_id)
                marked = {state: number for state, number in counts.items() if number}
                print("review states recorded: "
                      + (", ".join(f"{number} {state}" for state, number in marked.items())
                         if marked else "none yet"))
                show_candidate()

        def current():
            if not self.records or not isinstance(picker.value, int):
                return None
            return self.records[min(picker.value, len(self.records) - 1)]

        def show_candidate(_=None) -> None:
            with detail_out:
                detail_out.clear_output(wait=True)
                record = current()
                if record is None:
                    print("press 'refresh candidates' first")
                    return
                print("\n".join(inspector.candidate_lines(record)))
            record = current()
            if record is not None:
                fasta_box.value = inspector.candidate_fasta(record)
                status.value = record["review"]["status"]
                notes.value = record["review"]["notes"]
                reviewer.value = record["review"]["reviewer"] or reviewer.value

        def step(offset: int):
            def handler(_=None):
                if not self.records or not isinstance(picker.value, int):
                    return
                picker.value = (picker.value + offset) % len(self.records)
            return handler

        def do_show(_=None) -> None:
            with view_out:
                view_out.clear_output(wait=True)
                if not self.records:
                    print("press 'refresh candidates' first")
                    return
                try:
                    if mode.value == "Compare View":
                        view, lines = inspector.compare_candidates(
                            self.campaign, self.records[:how_many.value], colour_by.value)
                    else:
                        record = current()
                        if record is None:
                            print("choose a candidate first")
                            return
                        view, lines = inspector.show_candidate(
                            self.campaign, record, colour_by.value,
                            highlight=tuple(highlight.value))
                except RuntimeError as failure:
                    print(failure)
                    return
                for line in lines:
                    print(f"  {line}")
                print("\nThe target is grey; each binder chain gets its own colour. Highlights "
                      "are drawn only where the residue label checked out against this very "
                      "structure file - anything that did not is listed above and not drawn.")
                view.show()

        def do_download(_=None) -> None:
            with fasta_out:
                fasta_out.clear_output(wait=True)
                record = current()
                if record is None or not fasta_box.value.strip():
                    print("choose a candidate first")
                    return
                folder = Path(hpc.RESULTS_ROOT) / "exports" / "sequences"
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    destination = folder / f"{record['identity']['design']}.fasta"
                    destination.write_text(fasta_box.value, encoding="utf-8", newline="\n")
                except OSError as failure:
                    print(f"could not write it: {failure}")
                    return
                print(f"written to {destination}")
                print("\n" + inspector.CONSTRUCT_NOTE)
                hpc.download_links([destination])

        def do_save_review(_=None) -> None:
            with review_out:
                review_out.clear_output(wait=True)
                record = current()
                if record is None:
                    print("choose a candidate first")
                    return
                if not self.campaign_id:
                    print("this campaign has no record in the research memory, so a review "
                          "cannot be attached to it. Press 'rescan results & refresh' in "
                          "section 3, then load the campaign again.")
                    return
                stored = self.store.set_review(self.campaign_id,
                                               record["identity"]["design"],
                                               status.value, notes.value, reviewer.value)
                for problem in stored.get("problems", []):
                    print(f"problem: {problem}")
                    return
                record["review"].update({"status": stored["status"], "notes": stored["notes"],
                                         "reviewer": stored["reviewer"],
                                         "updated_at": stored["updated_at"]})
                print(f"{record['identity']['design']}: {stored['status']}")
                print(f"saved to {self.store.path}")
                print("The campaign's own ranking CSV and .cif files were not touched. A review "
                      "lives only in the research memory.")
                picker.options = [
                    (f"rank {item['identity']['rank']:<4} {item['identity']['design']}"
                     f"   [{item['review']['status']}]", index)
                    for index, item in enumerate(self.records)]
                print()
                show_shortlist()

        def show_shortlist() -> None:
            marked = self.store.shortlist(self.campaign_id) if self.campaign_id else []
            if not marked:
                print("Nothing is on the shortlist for this campaign yet.")
                return
            print(f"PI shortlist for this campaign ({len(marked)}):")
            for row in marked:
                print(f"  {row['design']:<24} {row['status']:<30} {row['updated_at'][:19]}")
                if row.get("notes"):
                    print(f"      {row['notes']}")

        def do_package(_=None) -> None:
            with review_out:
                review_out.clear_output(wait=True)
                if self.campaign is None:
                    print("load a campaign in section 3 first")
                    return
                built = inspector.review_package(
                    self.campaign, campaign_id=self.campaign_id, limit=count.value,
                    modality=modality_override.value.strip(),
                    shortlisted_only=shortlist_only.value)
                print(f"folder     : {built['folder']}")
                print(f"candidates : {built['candidates']}")
                print(f"files      : {len(built['files'])}")
                for filename in sorted(set(built["files"])):
                    print("   ", filename)
                if built.get("zip"):
                    print(f"zip        : {built['zip']}  "
                          f"({built.get('zip_bytes', 0) / 1e6:.1f} MB)")
                for problem in built["problems"]:
                    print(f"problem    : {problem}")
                print("\nThe package distinguishes model-generated sequences from "
                      "expression-ready constructs, in its own file, and records no affinity or "
                      "experimental result because none has been measured. The campaign's "
                      "original files were copied, never modified.")
                if built.get("zip"):
                    hpc.download_links([built["zip"]])

        mode.observe(on_mode, names="value")
        picker.observe(lambda change: show_candidate(), names="value")
        refresh.on_click(do_refresh)
        previous.on_click(step(-1))
        following.on_click(step(1))
        show.on_click(do_show)
        download.on_click(do_download)
        save_review.on_click(do_save_review)
        package.on_click(do_package)
        on_mode()

        self._inspector_tab = {
            "mode": mode, "count": count, "picker": picker, "colour_by": colour_by,
            "highlight": highlight, "how_many": how_many, "status": status, "notes": notes,
            "reviewer": reviewer, "shortlist_only": shortlist_only,
            "modality_override": modality_override, "fasta_box": fasta_box,
            "on_mode": on_mode, "refresh": do_refresh, "show_candidate": show_candidate,
            "next": step(1), "previous": step(-1), "show": do_show, "download": do_download,
            "save_review": do_save_review, "package": do_package, "current": current,
        }

        identity = widgets.VBox([
            _note("For each accepted candidate: <b>A</b> its identity, <b>B</b> where it binds "
                  "on the target, <b>C</b> the sequences to evaluate experimentally, and "
                  "<b>D</b> the 3D complex. Everything is read from the campaign's own output - "
                  "no sequence, residue or metric is synthesised, and the list is never padded. "
                  "Predicted contacts are predictions, not a mapped epitope."),
            count, modality_override, refresh, picker,
            widgets.HBox([previous, following]), detail_out])

        structure = widgets.VBox([
            colour_by, highlight, how_many, widgets.HBox([mode, show]), view_out])

        sequences = widgets.VBox([
            _note("The model's own sequence, with VH/VL named where the scaffold framework "
                  "proves which is which and the CDR loops annotated. <b>These are "
                  "model-generated sequences, not expression-ready constructs</b> - no leader, "
                  "tag, linker or vector is included."),
            fasta_box, download, fasta_out])

        review = widgets.VBox([
            _note("This lab's own verdict on a candidate, stored in the research memory on "
                  "project storage. <b>The campaign's ranking CSV and .cif files are never "
                  "modified.</b> A review survives a kernel restart because it was never in a "
                  "widget."),
            status, reviewer, notes, save_review,
            _section("experimental review package"),
            shortlist_only, package, review_out])

        sections = widgets.Accordion(children=[identity, structure, sequences, review])
        for index, text in enumerate(("A-B. Candidate, and where it binds",
                                      "D. The 3D complex",
                                      "C. Sequences to evaluate experimentally",
                                      "Review, shortlist and export")):
            _title(sections, index, text)
        sections.selected_index = 0
        return sections


def _optional_int(box) -> int | None:
    text = str(getattr(box, "value", box) or "").strip()
    return int(text) if text.lstrip("-").isdigit() else None
