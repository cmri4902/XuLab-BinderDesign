"""Xu Lab BindCraft2 - persistent research memory on project storage.

One SQLite file under the deployment's project root holds everything the
platform has to remember between notebook sessions, kernel restarts and source
updates:

  * the prepared target library (Feature 1),
  * every campaign ever submitted or rediscovered (Feature 4),
  * the accepted candidates each campaign produced,
  * the researcher's and PI's review of each candidate (Feature 6).

Why a database and not widget state
-----------------------------------
Jupyter's saved widget state is the single least reliable thing in a notebook:
it is lost on a kernel restart, it is not shared between two notebooks, and a
re-executed cell silently rebuilds a widget with its default value. Nothing in
this platform may depend on it. The notebook's controls are therefore
*regenerated from this store* on every run, and the store is the only record.

Why it lives under the project root
-----------------------------------
The source tree in `$HOME` is replaceable - a `git pull` or a redeploy can
overwrite it. Project storage is where the results already live, so the memory
of a campaign sits beside the campaign it describes. Replacing the source tree
cannot lose research history, and a development deployment's memory is a
different file from production's because its project root is different.

What this module refuses to do
------------------------------
  * It never writes into a campaign's own output files. Reviews, notes and
    shortlists live here; `3_Ranked/!_Ranked.csv` and the `.cif` files are read
    and never touched.
  * It never claims a target has been tested. `tested` starts at 0 for every
    record and is only ever set from an explicit call, so a prepared target is
    never silently presented as proven.
  * It never overwrites a campaign's results directory. A results directory is
    unique in the `campaigns` table; a second campaign aimed at the same
    directory is reported as a collision rather than recorded over the first.
  * It never fails the notebook. An unwritable project root degrades to a
    readable error on the returned object, not a traceback mid-cell.

Migration and backup
--------------------
`SCHEMA_VERSION` is stored in the file. Opening a file written by an older
version copies it to `<name>.backup-v<old>-<timestamp>` *before* applying any
migration, so a schema change can never be the thing that loses history.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

# The helper layer owns the paths; this module never invents one.
try:
    import xulab_hpc as hpc
except ImportError:                                                   # pragma: no cover
    hpc = None                                                        # type: ignore[assignment]

SCHEMA_VERSION = 1

# One review vocabulary, used by the store, the UI and the export package, so a
# status can never be spelled two ways. The order is the order a candidate
# normally travels through, which is also the order the UI lists.
REVIEW_STATES = (
    "not reviewed",
    "shortlisted",
    "needs additional analysis",
    "rejected",
    "sent for experimental testing",
    "experimentally validated",
    "experimentally failed",
)
DEFAULT_REVIEW_STATE = REVIEW_STATES[0]

# Statuses that mean the candidate is on the PI's list, for the shortlist view.
SHORTLIST_STATES = ("shortlisted", "sent for experimental testing",
                    "experimentally validated")

SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_version (
    version     INTEGER NOT NULL,
    applied_at  TEXT    NOT NULL
);

-- Feature 1: the offline target library.
-- `source_path` is the file the target came from and is never written to;
-- `prepared_path` is the single-chain file this platform wrote. Keeping both
-- means a target can always be re-derived from its original.
CREATE TABLE IF NOT EXISTS targets (
    target_id       TEXT PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    source_kind     TEXT NOT NULL DEFAULT 'unknown',
    source_path     TEXT NOT NULL DEFAULT '',
    source_sha256   TEXT NOT NULL DEFAULT '',
    prepared_path   TEXT NOT NULL DEFAULT '',
    prepared_sha256 TEXT NOT NULL DEFAULT '',
    file_format     TEXT NOT NULL DEFAULT '',
    chain           TEXT NOT NULL DEFAULT '',
    sequence        TEXT NOT NULL DEFAULT '',
    residue_first   INTEGER,
    residue_last    INTEGER,
    residue_count   INTEGER NOT NULL DEFAULT 0,
    hotspots        TEXT NOT NULL DEFAULT '',
    coldspots       TEXT NOT NULL DEFAULT '',
    metadata_json   TEXT NOT NULL DEFAULT '{}',
    provenance      TEXT NOT NULL DEFAULT '',
    -- Never assume a prepared target has been through a campaign. 0 until an
    -- explicit call says otherwise, and the note records what the evidence was.
    tested          INTEGER NOT NULL DEFAULT 0,
    tested_note     TEXT NOT NULL DEFAULT '',
    deployment      TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL DEFAULT '',
    updated_at      TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS targets_by_checksum ON targets (source_sha256, chain);

-- Feature 4: persistent campaign memory.
CREATE TABLE IF NOT EXISTS campaigns (
    campaign_id     TEXT PRIMARY KEY,
    name            TEXT NOT NULL DEFAULT '',
    deployment      TEXT NOT NULL DEFAULT '',
    target_name     TEXT NOT NULL DEFAULT '',
    target_path     TEXT NOT NULL DEFAULT '',
    target_sha256   TEXT NOT NULL DEFAULT '',
    modality        TEXT NOT NULL DEFAULT '',
    config_json     TEXT NOT NULL DEFAULT '{}',
    config_path     TEXT NOT NULL DEFAULT '',
    git_commit      TEXT NOT NULL DEFAULT '',
    slurm_job_id    TEXT NOT NULL DEFAULT '',
    submitted_at    TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'unknown',
    final_status    TEXT NOT NULL DEFAULT '',
    trajectories    INTEGER NOT NULL DEFAULT 0,
    accepted        INTEGER NOT NULL DEFAULT 0,
    rejected        INTEGER NOT NULL DEFAULT 0,
    results_dir     TEXT NOT NULL DEFAULT '' UNIQUE,
    source_tree     TEXT NOT NULL DEFAULT '',
    project_root    TEXT NOT NULL DEFAULT '',
    -- 1 when this row was reconstructed from a folder found on disk rather than
    -- recorded at submission, so a report can say which it is.
    discovered      INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT '',
    updated_at      TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS campaigns_by_name ON campaigns (name);
CREATE INDEX IF NOT EXISTS campaigns_by_job  ON campaigns (slurm_job_id);

-- The candidate identifiers and output paths a campaign produced. This is an
-- index into the campaign's own files, not a copy of them.
CREATE TABLE IF NOT EXISTS candidates (
    campaign_id     TEXT NOT NULL,
    design          TEXT NOT NULL,
    rank            TEXT NOT NULL DEFAULT '',
    accepted        INTEGER NOT NULL DEFAULT 1,
    structure_path  TEXT NOT NULL DEFAULT '',
    sequence        TEXT NOT NULL DEFAULT '',
    updated_at      TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (campaign_id, design)
);

-- Feature 6: the review, held apart from the pipeline's own output.
CREATE TABLE IF NOT EXISTS reviews (
    campaign_id     TEXT NOT NULL,
    design          TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'not reviewed',
    notes           TEXT NOT NULL DEFAULT '',
    reviewer        TEXT NOT NULL DEFAULT '',
    updated_at      TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (campaign_id, design)
);
"""


def now() -> str:
    """One timestamp format everywhere, local time with its offset."""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def new_id() -> str:
    return uuid.uuid4().hex


def checksum(path, blocksize: int = 1 << 20) -> str:
    """The SHA-256 of a file, or "" if it cannot be read.

    An unreadable file gets no checksum rather than a fabricated one: an empty
    string says "not established", which a caller can act on.
    """
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(blocksize), b""):
                digest.update(block)
        return digest.hexdigest()
    except (OSError, ValueError):
        return ""


def git_commit(tree=None) -> str:
    """The commit the source tree is on, with `-dirty` when it has edits.

    Recorded on every campaign so a result can be traced back to the code that
    produced it. A tree that is not a checkout returns "" rather than a guess.
    """
    root = Path(tree) if tree else (Path(hpc.SOURCE_TREE) if hpc else Path.cwd())
    try:
        finished = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, timeout=30)
        if finished.returncode != 0:
            return ""
        commit = finished.stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=30)
        if dirty.returncode == 0 and dirty.stdout.strip():
            commit += "-dirty"
        return commit
    except (OSError, subprocess.SubprocessError):
        return ""


def database_path() -> Path:
    """Where this deployment's memory lives.

    `XULAB_MEMORY` overrides it outright, which is how the tests and a Windows
    workstation point it at a scratch directory. Otherwise it sits at the top of
    the project root, beside the results it describes.
    """
    override = os.environ.get("XULAB_MEMORY", "").strip()
    if override:
        return Path(override)
    root = Path(hpc.PROJECT_ROOT) if hpc else Path.cwd()
    return root / ".xulab_memory.sqlite3"


@dataclass
class StoreStatus:
    """Whether the memory is usable, and why not when it is not."""
    path: str = ""
    opened: bool = False
    version: int = 0
    created: bool = False
    migrated_from: int = 0
    backup: str = ""
    problems: list = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"memory file   : {self.path}"]
        if not self.opened:
            lines.append("state         : UNAVAILABLE")
            lines += [f"problem       : {problem}" for problem in self.problems]
            lines.append("The platform still runs: the library, history and reviews are the")
            lines.append("only features that need the file, and they will say so rather than")
            lines.append("appear empty.")
            return "\n".join(lines)
        lines.append(f"schema        : v{self.version}"
                     + (" (created now)" if self.created else ""))
        if self.migrated_from:
            lines.append(f"migrated      : from v{self.migrated_from}")
            lines.append(f"backup        : {self.backup}")
        for problem in self.problems:
            lines.append(f"note          : {problem}")
        return "\n".join(lines)


class Store:
    """The platform's memory. Every method is safe to call on a broken store.

    A method that reads returns an empty result when the file could not be
    opened; a method that writes returns a problem string. Nothing raises
    sqlite3 errors at the caller, because a notebook cell that dies on a
    database error loses the researcher's unsaved typing along with it.
    """

    def __init__(self, path=None):
        self.path = Path(path) if path else database_path()
        self.status = StoreStatus(path=str(self.path))
        self._open()

    # -- lifecycle ---------------------------------------------------------- #

    def _open(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as failure:
            self.status.problems.append(f"cannot create {self.path.parent}: {failure}")
            return
        existed = self.path.is_file()
        try:
            with self._connect() as connection:
                found = self._read_version(connection)
                if existed and found and found > SCHEMA_VERSION:
                    self.status.problems.append(
                        f"this file was written by a newer version of the platform "
                        f"(schema v{found}, this code understands v{SCHEMA_VERSION}). It is left "
                        "untouched: update the source tree rather than downgrade the memory.")
                    return
                if existed and found and found < SCHEMA_VERSION:
                    self._backup(found)
                    self.status.migrated_from = found
                connection.executescript(SCHEMA)
                self._write_version(connection)
                self.status.version = SCHEMA_VERSION
                self.status.created = not existed
                self.status.opened = True
        except sqlite3.Error as failure:
            self.status.problems.append(f"sqlite could not open it: {failure}")

    @contextmanager
    def _connect(self):
        connection = sqlite3.connect(str(self.path), timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            # WAL survives an interrupted kernel better than the default journal,
            # which matters when a notebook is killed mid-write.
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            yield connection
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _read_version(connection) -> int:
        try:
            row = connection.execute(
                "SELECT version FROM schema_version ORDER BY version DESC LIMIT 1").fetchone()
            return int(row["version"]) if row else 0
        except sqlite3.Error:
            return 0

    @staticmethod
    def _write_version(connection) -> None:
        row = connection.execute(
            "SELECT version FROM schema_version WHERE version = ?", (SCHEMA_VERSION,)).fetchone()
        if not row:
            connection.execute("INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                               (SCHEMA_VERSION, now()))

    def _backup(self, from_version: int) -> None:
        """Copy the file aside before a migration touches it."""
        stamp = time.strftime("%Y%m%dT%H%M%S")
        backup = self.path.with_name(f"{self.path.name}.backup-v{from_version}-{stamp}")
        try:
            shutil.copy2(self.path, backup)
            self.status.backup = str(backup)
        except OSError as failure:
            self.status.problems.append(
                f"could not back the memory up before migrating ({failure}); the migration was "
                "still applied, and SQLite's own transaction is the only safety net it had")

    # -- generic helpers ---------------------------------------------------- #

    def _query(self, sql: str, parameters=()) -> list[dict]:
        if not self.status.opened:
            return []
        try:
            with self._connect() as connection:
                return [dict(row) for row in connection.execute(sql, parameters).fetchall()]
        except sqlite3.Error:
            return []

    def _write(self, sql: str, parameters=()) -> str:
        """Run one statement; return "" on success or a readable problem."""
        if not self.status.opened:
            return (f"the memory file is not available ({'; '.join(self.status.problems)}), "
                    "so nothing was recorded")
        try:
            with self._connect() as connection:
                connection.execute(sql, parameters)
            return ""
        except sqlite3.Error as failure:
            return f"could not write to the memory file: {failure}"

    # -- Feature 1: targets ------------------------------------------------- #

    def target_id_for(self, source_sha256: str, chain: str, first=None, last=None) -> str:
        """A stable id for one selection out of one file.

        Derived from the source checksum and the selection, so preparing the same
        chain of the same file twice produces the same id - which is how a
        duplicate record is recognised rather than created.
        """
        material = f"{source_sha256}|{chain}|{first if first is not None else ''}|" \
                   f"{last if last is not None else ''}"
        return hashlib.sha256(material.encode("utf-8")).hexdigest()[:32]

    def save_target(self, record: dict) -> dict:
        """Insert or update one library target; returns the stored row.

        Duplicate avoidance works on the identity of the *selection*, not on the
        name: the same chain of the same file prepared twice updates the existing
        record rather than adding a second. A different name for the same
        selection renames the record, which is what a researcher correcting a
        typo means.

        `tested` is never raised here. A save, including an update, leaves the
        tested flag exactly as it was, because preparing a file is not evidence
        that a campaign has ever run against it.
        """
        record = dict(record)
        problems: list[str] = []
        source_sha = record.get("source_sha256") or ""
        chain = record.get("chain") or ""
        target_id = record.get("target_id") or self.target_id_for(
            source_sha, chain, record.get("residue_first"), record.get("residue_last"))
        record["target_id"] = target_id

        existing = self.target(target_id)
        name = (record.get("name") or "").strip() or f"target_{target_id[:8]}"
        clash = self.target_by_name(name)
        if clash and clash["target_id"] != target_id:
            problems.append(
                f"the name {name!r} already names a different prepared target "
                f"({clash.get('prepared_path') or clash.get('source_path')}). Saved as "
                f"{name}_{target_id[:6]} instead, so neither record is overwritten.")
            name = f"{name}_{target_id[:6]}"
        record["name"] = name

        columns = ("target_id", "name", "source_kind", "source_path", "source_sha256",
                   "prepared_path", "prepared_sha256", "file_format", "chain", "sequence",
                   "residue_first", "residue_last", "residue_count", "hotspots", "coldspots",
                   "metadata_json", "provenance", "deployment", "created_at", "updated_at")
        values = {name_: record.get(name_) for name_ in columns}
        values["metadata_json"] = json.dumps(record.get("metadata") or
                                             json.loads(record.get("metadata_json") or "{}"))
        values["deployment"] = record.get("deployment") or (hpc.DEPLOYMENT if hpc else "")
        values["created_at"] = (existing or {}).get("created_at") or now()
        values["updated_at"] = now()
        for key in ("source_kind", "source_path", "source_sha256", "prepared_path",
                    "prepared_sha256", "file_format", "chain", "sequence", "hotspots",
                    "coldspots", "provenance"):
            values[key] = str(values.get(key) or "")
        values["residue_count"] = int(values.get("residue_count") or 0)

        placeholders = ", ".join("?" for _ in columns)
        assignments = ", ".join(f"{name_}=excluded.{name_}" for name_ in columns
                                if name_ not in ("target_id", "created_at"))
        failure = self._write(
            f"INSERT INTO targets ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(target_id) DO UPDATE SET {assignments}",
            tuple(values[name_] for name_ in columns))
        if failure:
            problems.append(failure)
        stored = self.target(target_id) or values
        stored = dict(stored)
        stored["problems"] = problems
        stored["replaced"] = bool(existing)
        return stored

    def targets(self, search: str = "") -> list[dict]:
        """Every library target, newest first, optionally filtered by text.

        The search is a plain case-insensitive substring over the name, the
        chain, the source file and the provenance, which is what a dropdown
        filter needs. Nothing is ranked or fuzzy-matched: a researcher looking
        for "CD19" should get exactly the records that say CD19.
        """
        rows = self._query("SELECT * FROM targets ORDER BY updated_at DESC, name ASC")
        text = search.strip().lower()
        if not text:
            return rows
        return [row for row in rows
                if text in " ".join(str(row.get(key) or "") for key in
                                    ("name", "chain", "source_path", "prepared_path",
                                     "provenance", "source_kind", "sequence")).lower()]

    def target(self, target_id: str) -> dict:
        rows = self._query("SELECT * FROM targets WHERE target_id = ?", (target_id,))
        return rows[0] if rows else {}

    def target_by_name(self, name: str) -> dict:
        rows = self._query("SELECT * FROM targets WHERE name = ?", (name,))
        return rows[0] if rows else {}

    def target_by_selection(self, source_sha256: str, chain: str, first=None,
                            last=None) -> dict:
        return self.target(self.target_id_for(source_sha256, chain, first, last))

    def mark_target_tested(self, target_id: str, note: str) -> str:
        """Record that a campaign has actually been run against this target.

        `note` has to say what the evidence is - a campaign name, a job id - and
        is stored verbatim, because "tested" with no evidence behind it is the
        claim this platform must not make.
        """
        if not note.strip():
            return ("refused: marking a target tested needs a note naming the evidence "
                    "(the campaign or job id it was used by)")
        return self._write("UPDATE targets SET tested = 1, tested_note = ?, updated_at = ? "
                           "WHERE target_id = ?", (note.strip(), now(), target_id))

    def forget_target(self, target_id: str) -> str:
        """Remove a library record. The files it points at are left on disk."""
        return self._write("DELETE FROM targets WHERE target_id = ?", (target_id,))

    # -- Feature 4: campaigns ----------------------------------------------- #

    def save_campaign(self, record: dict) -> dict:
        """Insert or update one campaign; returns the stored row.

        Keyed on `results_dir` as well as `campaign_id`, because the results
        directory is the thing that must never be written twice: a second
        campaign pointed at an existing directory updates that directory's
        record instead of creating a rival one.
        """
        record = dict(record)
        problems: list[str] = []
        results_dir = str(record.get("results_dir") or "")
        existing = {}
        if record.get("campaign_id"):
            existing = self.campaign(record["campaign_id"])
        if not existing and results_dir:
            existing = self.campaign_by_results_dir(results_dir)
        campaign_id = (existing.get("campaign_id") if existing
                       else record.get("campaign_id") or new_id())
        record["campaign_id"] = campaign_id

        columns = ("campaign_id", "name", "deployment", "target_name", "target_path",
                   "target_sha256", "modality", "config_json", "config_path", "git_commit",
                   "slurm_job_id", "submitted_at", "status", "final_status", "trajectories",
                   "accepted", "rejected", "results_dir", "source_tree", "project_root",
                   "discovered", "created_at", "updated_at")
        values = {name_: record.get(name_) for name_ in columns}
        if record.get("config") is not None:
            values["config_json"] = json.dumps(record["config"], indent=2, default=str)
        values["config_json"] = values.get("config_json") or "{}"
        values["deployment"] = record.get("deployment") or (hpc.DEPLOYMENT if hpc else "")
        values["created_at"] = existing.get("created_at") or now()
        values["updated_at"] = now()
        values["status"] = str(values.get("status") or "unknown")
        for key in ("name", "target_name", "target_path", "target_sha256", "modality",
                    "config_path", "git_commit", "slurm_job_id", "submitted_at",
                    "final_status", "results_dir", "source_tree", "project_root"):
            values[key] = str(values.get(key) or "")
        for key in ("trajectories", "accepted", "rejected", "discovered"):
            values[key] = int(values.get(key) or 0)

        placeholders = ", ".join("?" for _ in columns)
        assignments = ", ".join(f"{name_}=excluded.{name_}" for name_ in columns
                                if name_ not in ("campaign_id", "created_at"))
        failure = self._write(
            f"INSERT INTO campaigns ({', '.join(columns)}) VALUES ({placeholders}) "
            f"ON CONFLICT(campaign_id) DO UPDATE SET {assignments}",
            tuple(values[name_] for name_ in columns))
        if failure:
            problems.append(failure)
        stored = dict(self.campaign(campaign_id) or values)
        stored["problems"] = problems
        stored["replaced"] = bool(existing)
        return stored

    def campaigns(self, search: str = "", deployment: str = "") -> list[dict]:
        rows = self._query("SELECT * FROM campaigns ORDER BY "
                           "COALESCE(NULLIF(submitted_at,''), updated_at) DESC")
        if deployment:
            rows = [row for row in rows if row.get("deployment") == deployment]
        text = search.strip().lower()
        if not text:
            return rows
        return [row for row in rows
                if text in " ".join(str(row.get(key) or "") for key in
                                    ("name", "target_name", "modality", "slurm_job_id",
                                     "results_dir", "status", "final_status")).lower()]

    def campaign(self, campaign_id: str) -> dict:
        rows = self._query("SELECT * FROM campaigns WHERE campaign_id = ?", (campaign_id,))
        return rows[0] if rows else {}

    def campaign_by_results_dir(self, results_dir: str) -> dict:
        rows = self._query("SELECT * FROM campaigns WHERE results_dir = ?", (str(results_dir),))
        return rows[0] if rows else {}

    def campaign_by_job(self, job_id: str) -> dict:
        rows = self._query("SELECT * FROM campaigns WHERE slurm_job_id = ? "
                           "ORDER BY updated_at DESC LIMIT 1", (str(job_id),))
        return rows[0] if rows else {}

    def update_campaign_status(self, campaign_id: str, status: str, final: str = "",
                               counts: dict | None = None) -> str:
        fields = ["status = ?", "updated_at = ?"]
        parameters: list = [status, now()]
        if final:
            fields.insert(1, "final_status = ?")
            parameters.insert(1, final)
        for key in ("trajectories", "accepted", "rejected"):
            if counts and key in counts:
                fields.insert(-1, f"{key} = ?")
                parameters.insert(len(parameters) - 1, int(counts[key]))
        parameters.append(campaign_id)
        return self._write(f"UPDATE campaigns SET {', '.join(fields)} WHERE campaign_id = ?",
                           tuple(parameters))

    def would_overwrite(self, results_dir: str) -> dict:
        """Whether a results directory is already claimed, and by what.

        Called before a submission so the notebook can refuse rather than let a
        second campaign write into the first one's folder. A directory that
        exists on disk but is in no record is reported too: an unrecorded folder
        full of results is exactly the case that must not be written over.
        """
        located = Path(results_dir)
        record = self.campaign_by_results_dir(str(located))
        on_disk = located.is_dir() and any(located.iterdir()) if located.is_dir() else False
        reasons = []
        if record:
            reasons.append(
                f"campaign {record['name']!r} (id {record['campaign_id'][:8]}, "
                f"job {record.get('slurm_job_id') or 'none recorded'}, "
                f"{record.get('accepted', 0)} accepted) already owns this directory")
        if on_disk and not record:
            reasons.append("this directory already holds files but is in no campaign record; "
                           "it is treated as occupied rather than written into")
        return {"directory": str(located), "claimed": bool(reasons), "record": record,
                "exists": located.is_dir(), "reasons": reasons}

    # -- candidates --------------------------------------------------------- #

    def save_candidates(self, campaign_id: str, candidates: list[dict]) -> str:
        """Replace the candidate index for one campaign.

        The index is derived from the campaign's own output, so rebuilding it is
        always safe: nothing a researcher typed lives here. Reviews are keyed
        separately and are not touched.
        """
        if not self.status.opened:
            return "the memory file is not available, so the candidate index was not recorded"
        try:
            with self._connect() as connection:
                connection.execute("DELETE FROM candidates WHERE campaign_id = ?", (campaign_id,))
                connection.executemany(
                    "INSERT INTO candidates (campaign_id, design, rank, accepted, "
                    "structure_path, sequence, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [(campaign_id, str(item.get("design") or ""), str(item.get("rank") or ""),
                      1 if item.get("accepted", True) else 0,
                      str(item.get("structure_path") or ""), str(item.get("sequence") or ""),
                      now()) for item in candidates if str(item.get("design") or "").strip()])
            return ""
        except sqlite3.Error as failure:
            return f"could not record the candidate index: {failure}"

    def candidates(self, campaign_id: str) -> list[dict]:
        return self._query("SELECT * FROM candidates WHERE campaign_id = ? "
                           "ORDER BY CAST(rank AS INTEGER), design", (campaign_id,))

    # -- Feature 6: reviews ------------------------------------------------- #

    def set_review(self, campaign_id: str, design: str, status: str = "",
                   notes: str | None = None, reviewer: str = "") -> dict:
        """Record or amend one candidate's review.

        `status` omitted keeps the status and only updates the notes, and
        `notes` omitted keeps the notes and only updates the status, so the UI
        can offer the two independently without one erasing the other.
        """
        if status and status not in REVIEW_STATES:
            return {"problems": [f"{status!r} is not a review state; one of "
                                 f"{', '.join(REVIEW_STATES)}"]}
        existing = self.review(campaign_id, design)
        final_status = status or existing.get("status") or DEFAULT_REVIEW_STATE
        final_notes = existing.get("notes", "") if notes is None else str(notes)
        final_reviewer = reviewer or existing.get("reviewer", "")
        failure = self._write(
            "INSERT INTO reviews (campaign_id, design, status, notes, reviewer, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(campaign_id, design) DO UPDATE SET "
            "status=excluded.status, notes=excluded.notes, reviewer=excluded.reviewer, "
            "updated_at=excluded.updated_at",
            (campaign_id, design, final_status, final_notes, final_reviewer, now()))
        stored = self.review(campaign_id, design)
        stored["problems"] = [failure] if failure else []
        return stored

    def review(self, campaign_id: str, design: str) -> dict:
        rows = self._query("SELECT * FROM reviews WHERE campaign_id = ? AND design = ?",
                           (campaign_id, design))
        if rows:
            return rows[0]
        return {"campaign_id": campaign_id, "design": design, "status": DEFAULT_REVIEW_STATE,
                "notes": "", "reviewer": "", "updated_at": ""}

    def reviews(self, campaign_id: str = "") -> list[dict]:
        if campaign_id:
            return self._query("SELECT * FROM reviews WHERE campaign_id = ? ORDER BY design",
                               (campaign_id,))
        return self._query("SELECT * FROM reviews ORDER BY updated_at DESC")

    def shortlist(self, campaign_id: str = "") -> list[dict]:
        """Every candidate anybody has put on the list, newest decision first."""
        marks = ",".join("?" for _ in SHORTLIST_STATES)
        if campaign_id:
            return self._query(
                f"SELECT * FROM reviews WHERE campaign_id = ? AND status IN ({marks}) "
                "ORDER BY updated_at DESC", (campaign_id, *SHORTLIST_STATES))
        return self._query(
            f"SELECT r.*, c.name AS campaign_name, c.results_dir AS results_dir "
            f"FROM reviews r LEFT JOIN campaigns c ON c.campaign_id = r.campaign_id "
            f"WHERE r.status IN ({marks}) ORDER BY r.updated_at DESC", SHORTLIST_STATES)

    def review_counts(self, campaign_id: str = "") -> dict:
        """How many candidates sit in each review state."""
        counts = {state: 0 for state in REVIEW_STATES}
        for row in self.reviews(campaign_id):
            state = row.get("status") or DEFAULT_REVIEW_STATE
            counts[state] = counts.get(state, 0) + 1
        return counts


# A process-wide handle, so repeatedly running a notebook cell does not open a
# new connection each time. `reset=True` is how a test or a deployment switch
# forces the next call to re-read XULAB_MEMORY.
_STORE: Store | None = None


def store(reset: bool = False) -> Store:
    global _STORE
    if reset or _STORE is None or str(_STORE.path) != str(database_path()):
        _STORE = Store()
    return _STORE
