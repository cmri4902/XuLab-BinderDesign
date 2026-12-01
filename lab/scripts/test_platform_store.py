#!/usr/bin/env python3
"""Tests for the persistent research memory (xulab_store).

Everything runs against a scratch SQLite file under a temporary directory, so
these tests touch no deployment, need no HPC and are safe on a login node or a
Windows workstation.

What is asserted here is mostly about refusals, because the store's job is to
hold research history safely and the ways it could lose or corrupt that history
are the things worth testing: a duplicate target record, a second campaign
written over the first one's results, a review lost because the notes were
updated without a status, a schema migration that drops the file, and a target
quietly presented as tested.

    python lab/scripts/test_platform_store.py

Exit 0 all assertions passed, 1 at least one failed.
"""

from __future__ import annotations

import os
import sqlite3
import sys
import tempfile
import traceback
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY / "lab" / "notebooks"))
os.environ["XULAB_BC2_HOME"] = str(REPOSITORY)
os.environ["XULAB_DEPLOYMENT"] = "test"

SCRATCH = Path(tempfile.mkdtemp(prefix="xulab_store_test_"))
os.environ["XULAB_PROJECT_ROOT"] = str(SCRATCH / "project")
os.environ["XULAB_MEMORY"] = str(SCRATCH / "memory.sqlite3")

import xulab_hpc as hpc                                               # noqa: E402,F401
import xulab_store as store_module                                    # noqa: E402

CHECKS = {"passed": 0, "failed": 0}


def check(condition, description: str) -> None:
    if condition:
        CHECKS["passed"] += 1
    else:
        CHECKS["failed"] += 1
        print(f"FAIL  {description}")


def equal(produced, expected, description: str) -> None:
    check(produced == expected, f"{description}: got {produced!r}, expected {expected!r}")


def fresh(name: str) -> store_module.Store:
    """A store of its own, so one test's rows cannot be another's fixture."""
    return store_module.Store(SCRATCH / f"{name}.sqlite3")


# --------------------------------------------------------------------------- #
# opening, schema, migration
# --------------------------------------------------------------------------- #

def test_opens_and_reports_itself() -> None:
    store = fresh("open")
    check(store.status.opened, "a new memory file opens")
    equal(store.status.version, store_module.SCHEMA_VERSION, "it carries the current schema")
    check(store.status.created, "it reports that it was created now")
    check("memory file" in store.status.summary(), "the summary names the file")
    reopened = store_module.Store(store.path)
    check(reopened.status.opened and not reopened.status.created,
          "reopening the same file does not report it as new")
    equal(reopened.status.migrated_from, 0, "and does not claim a migration")


def test_an_unwritable_location_is_an_outcome_not_a_crash() -> None:
    # A file where a directory has to be: the parent cannot be created.
    blocker = SCRATCH / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    store = store_module.Store(blocker / "nested" / "memory.sqlite3")
    check(not store.status.opened, "an unwritable location does not open")
    check(store.status.problems, "and says why")
    equal(store.targets(), [], "a read on a broken store returns nothing")
    equal(store.campaigns(), [], "including campaigns")
    problem = store.set_review("c", "d", "shortlisted", "x").get("problems")
    check(problem and "not available" in problem[0],
          "a write on a broken store reports it rather than raising")
    saved = store.save_target({"name": "x", "source_sha256": "a", "chain": "A"})
    check(saved.get("problems"), "saving a target on a broken store reports a problem")


def test_a_newer_schema_is_left_alone() -> None:
    path = SCRATCH / "future.sqlite3"
    connection = sqlite3.connect(str(path))
    connection.executescript(store_module.SCHEMA)
    connection.execute("INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                       (store_module.SCHEMA_VERSION + 5, store_module.now()))
    connection.commit()
    connection.close()
    store = store_module.Store(path)
    check(not store.status.opened, "a file from a newer version is not opened")
    check(any("newer version" in problem for problem in store.status.problems),
          "and the refusal says so")


def test_a_migration_backs_the_file_up_first() -> None:
    path = SCRATCH / "old.sqlite3"
    connection = sqlite3.connect(str(path))
    connection.executescript(store_module.SCHEMA)
    connection.execute("INSERT INTO schema_version (version, applied_at) VALUES (0, '')")
    connection.execute("DELETE FROM schema_version WHERE version = 0")
    connection.execute("INSERT INTO schema_version (version, applied_at) VALUES (?, ?)",
                       (store_module.SCHEMA_VERSION - 1 if store_module.SCHEMA_VERSION > 1 else 1,
                        store_module.now()))
    connection.commit()
    connection.close()
    if store_module.SCHEMA_VERSION == 1:
        # With only one schema version in existence there is no older file to
        # migrate from. The backup path is still exercised directly, because the
        # first real migration must not be the first time it runs.
        store = store_module.Store(path)
        store._backup(0)
        check(store.status.backup and Path(store.status.backup).is_file(),
              "the backup helper copies the file aside before a migration")
        check("backup-v0-" in Path(store.status.backup).name,
              "and names the version it came from")
        return
    store = store_module.Store(path)
    equal(store.status.migrated_from, store_module.SCHEMA_VERSION - 1, "a migration is reported")
    check(Path(store.status.backup).is_file(), "and the file was backed up first")


# --------------------------------------------------------------------------- #
# Feature 1: targets
# --------------------------------------------------------------------------- #

def test_the_same_selection_twice_is_one_record() -> None:
    store = fresh("targets")
    first = store.save_target({"name": "hCD19", "source_sha256": "abc123", "chain": "A",
                               "residue_count": 227, "source_path": "/tmp/x.pdb",
                               "prepared_path": "/tmp/prepared/x.pdb"})
    second = store.save_target({"name": "hCD19", "source_sha256": "abc123", "chain": "A",
                                "residue_count": 227, "hotspots": "A162"})
    equal(first["target_id"], second["target_id"], "the same file and chain give one id")
    equal(len(store.targets()), 1, "so the library holds one record, not two")
    equal(store.target(first["target_id"])["hotspots"], "A162", "the update was applied")
    check(second["replaced"], "the second save reports that it replaced a record")

    other_chain = store.save_target({"name": "hCD19_B", "source_sha256": "abc123", "chain": "B"})
    check(other_chain["target_id"] != first["target_id"],
          "a different chain of the same file is a different target")
    equal(len(store.targets()), 2, "and gets its own record")

    ranged = store.save_target({"name": "hCD19_trimmed", "source_sha256": "abc123",
                                "chain": "A", "residue_first": 21, "residue_last": 277})
    check(ranged["target_id"] != first["target_id"],
          "a different residue range is a different target")


def test_a_name_clash_does_not_overwrite_a_different_target() -> None:
    store = fresh("clash")
    store.save_target({"name": "shared", "source_sha256": "one", "chain": "A"})
    second = store.save_target({"name": "shared", "source_sha256": "two", "chain": "A"})
    check(second["name"].startswith("shared_"),
          f"the second target is renamed rather than overwriting the first: {second['name']}")
    check(any("already names a different prepared target" in problem
              for problem in second["problems"]), "and the clash is reported")
    equal(len(store.targets()), 2, "both records survive")


def test_a_saved_target_is_never_tested() -> None:
    store = fresh("tested")
    saved = store.save_target({"name": "t", "source_sha256": "s", "chain": "A"})
    equal(saved["tested"], 0, "a freshly saved target is not marked tested")
    again = store.save_target({"name": "t", "source_sha256": "s", "chain": "A",
                               "residue_count": 100})
    equal(again["tested"], 0, "and updating it does not mark it tested either")

    refusal = store.mark_target_tested(saved["target_id"], "   ")
    check(refusal.startswith("refused:"), "marking it tested with no evidence is refused")
    equal(store.target(saved["target_id"])["tested"], 0, "and nothing was changed")

    equal(store.mark_target_tested(saved["target_id"], "campaign c job 42"), "",
          "marking it tested with evidence succeeds")
    record = store.target(saved["target_id"])
    equal(record["tested"], 1, "the flag is set")
    equal(record["tested_note"], "campaign c job 42", "and the evidence is stored verbatim")

    # The flag must survive a later save, which is what happens when a target is
    # re-prepared after it has been used.
    store.save_target({"name": "t", "source_sha256": "s", "chain": "A", "hotspots": "A1"})
    equal(store.target(saved["target_id"])["tested"], 1,
          "re-saving a used target does not reset the record of its use")


def test_the_library_search_is_plain_text() -> None:
    store = fresh("search")
    store.save_target({"name": "hCD19_ECD", "source_sha256": "a", "chain": "A",
                       "source_path": "/library/6al5.pdb"})
    store.save_target({"name": "hPDL1", "source_sha256": "b", "chain": "A",
                       "source_path": "/library/pdl1.pdb"})
    equal([row["name"] for row in store.targets("cd19")], ["hCD19_ECD"],
          "the search matches a name, case-insensitively")
    equal([row["name"] for row in store.targets("pdl1.pdb")], ["hPDL1"],
          "and matches the source path")
    equal(len(store.targets("")), 2, "an empty search returns everything")
    equal(store.targets("nothing like this"), [], "a miss returns nothing, not everything")


# --------------------------------------------------------------------------- #
# Feature 4: campaigns
# --------------------------------------------------------------------------- #

def test_one_results_directory_is_one_campaign() -> None:
    store = fresh("campaigns")
    first = store.save_campaign({"name": "run_one", "results_dir": "/results/run_one",
                                 "slurm_job_id": "100", "config": {"a": 1}})
    second = store.save_campaign({"name": "run_one_again", "results_dir": "/results/run_one",
                                  "slurm_job_id": "101"})
    equal(first["campaign_id"], second["campaign_id"],
          "a second campaign aimed at the same directory updates the first record")
    equal(len(store.campaigns()), 1, "so there is one record for one directory")
    equal(store.campaign(first["campaign_id"])["slurm_job_id"], "101",
          "the newer job id is recorded")
    equal(store.campaign(first["campaign_id"])["created_at"], first["created_at"],
          "and the original creation time is kept")
    check(store.campaign_by_job("101"), "a campaign is findable by its job id")


def test_an_occupied_results_directory_is_reported() -> None:
    store = fresh("overwrite")
    folder = SCRATCH / "occupied"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "something.csv").write_text("x", encoding="utf-8")

    unrecorded = store.would_overwrite(str(folder))
    check(unrecorded["claimed"], "a directory with files in it but no record is occupied")
    check(any("in no campaign record" in reason for reason in unrecorded["reasons"]),
          "and the reason says it is unrecorded")

    store.save_campaign({"name": "owner", "results_dir": str(folder), "accepted": 3,
                         "slurm_job_id": "7"})
    recorded = store.would_overwrite(str(folder))
    check(recorded["claimed"], "a recorded directory is occupied")
    check(any("'owner'" in reason and "3 accepted" in reason
              for reason in recorded["reasons"]),
          f"and names the campaign that owns it: {recorded['reasons']}")

    free = store.would_overwrite(str(SCRATCH / "never_used"))
    check(not free["claimed"], "an unused directory is not occupied")


def test_the_configuration_snapshot_round_trips() -> None:
    store = fresh("config")
    settings = {"campaign_name": "c", "modality": ["scFv"],
                "targets": [{"name": "t", "target_path": "/t.pdb", "hotspots": "A1,A2"}],
                "max_trajectories": 500}
    stored = store.save_campaign({"name": "c", "results_dir": "/r/c", "config": settings})
    import json
    equal(json.loads(stored["config_json"]), settings,
          "the full configuration snapshot comes back exactly as given")


def test_status_updates_keep_the_counts() -> None:
    store = fresh("status")
    stored = store.save_campaign({"name": "c", "results_dir": "/r/c", "status": "PENDING"})
    equal(store.update_campaign_status(stored["campaign_id"], "RUNNING"), "",
          "a status update succeeds")
    equal(store.campaign(stored["campaign_id"])["status"], "RUNNING", "and is applied")
    equal(store.campaign(stored["campaign_id"])["final_status"], "",
          "a non-terminal state leaves the final status empty")
    store.update_campaign_status(stored["campaign_id"], "COMPLETED", "COMPLETED",
                                 {"accepted": 4, "trajectories": 120, "rejected": 9})
    record = store.campaign(stored["campaign_id"])
    equal((record["status"], record["final_status"]), ("COMPLETED", "COMPLETED"),
          "a terminal state is recorded twice over")
    equal((record["accepted"], record["trajectories"], record["rejected"]), (4, 120, 9),
          "and the counts are stored")


def test_the_candidate_index_is_rebuildable() -> None:
    store = fresh("candidates")
    stored = store.save_campaign({"name": "c", "results_dir": "/r/c"})
    identifier = stored["campaign_id"]
    equal(store.save_candidates(identifier, [
        {"design": "d1", "rank": "1", "structure_path": "/r/c/d1.cif", "sequence": "AAA"},
        {"design": "d2", "rank": "2"},
        {"design": "   ", "rank": "3"}]), "", "the index is written")
    equal([row["design"] for row in store.candidates(identifier)], ["d1", "d2"],
          "a blank design id is not indexed")
    store.set_review(identifier, "d1", "shortlisted", "keep")
    store.save_candidates(identifier, [{"design": "d1", "rank": "1"}])
    equal(len(store.candidates(identifier)), 1, "rebuilding the index replaces it")
    equal(store.review(identifier, "d1")["status"], "shortlisted",
          "and a rebuild does not touch the review, which is keyed separately")


# --------------------------------------------------------------------------- #
# Feature 6: reviews
# --------------------------------------------------------------------------- #

def test_a_review_holds_status_and_notes_independently() -> None:
    store = fresh("reviews")
    identifier = store.save_campaign({"name": "c", "results_dir": "/r/c"})["campaign_id"]

    fresh_review = store.review(identifier, "never_reviewed")
    equal(fresh_review["status"], store_module.DEFAULT_REVIEW_STATE,
          "an unreviewed candidate reads as 'not reviewed'")
    equal(fresh_review["notes"], "", "with no notes")

    store.set_review(identifier, "d1", "shortlisted", "strong HCDR3")
    store.set_review(identifier, "d1", notes="PI: order first")
    record = store.review(identifier, "d1")
    equal(record["status"], "shortlisted", "updating the notes alone keeps the status")
    equal(record["notes"], "PI: order first", "and applies the notes")
    store.set_review(identifier, "d1", "sent for experimental testing")
    equal(store.review(identifier, "d1")["notes"], "PI: order first",
          "updating the status alone keeps the notes")

    refusal = store.set_review(identifier, "d1", "definitely binds")
    check(refusal.get("problems"), "an invented review state is refused")
    equal(store.review(identifier, "d1")["status"], "sent for experimental testing",
          "and nothing was changed")


def test_every_declared_review_state_is_storable() -> None:
    store = fresh("states")
    identifier = store.save_campaign({"name": "c", "results_dir": "/r/c"})["campaign_id"]
    for index, state in enumerate(store_module.REVIEW_STATES):
        stored = store.set_review(identifier, f"d{index}", state)
        equal(stored["status"], state, f"{state!r} is storable")
    counts = store.review_counts(identifier)
    check(all(counts[state] == 1 for state in store_module.REVIEW_STATES),
          "each state is counted once")
    shortlisted = {row["design"] for row in store.shortlist(identifier)}
    equal(len(shortlisted), len(store_module.SHORTLIST_STATES),
          "only the shortlist states appear on the shortlist")
    for state in ("rejected", "not reviewed", "needs additional analysis",
                  "experimentally failed"):
        check(state not in {row["status"] for row in store.shortlist(identifier)},
              f"{state!r} is not on the shortlist")


def test_the_cross_campaign_shortlist_names_its_campaign() -> None:
    store = fresh("cross")
    one = store.save_campaign({"name": "alpha", "results_dir": "/r/alpha"})["campaign_id"]
    two = store.save_campaign({"name": "beta", "results_dir": "/r/beta"})["campaign_id"]
    store.set_review(one, "d1", "shortlisted")
    store.set_review(two, "d9", "experimentally validated")
    rows = store.shortlist()
    equal(len(rows), 2, "both campaigns' marks appear")
    names = {row.get("campaign_name") for row in rows}
    equal(names, {"alpha", "beta"}, "and each row names its campaign")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #

def test_a_checksum_is_established_or_empty() -> None:
    sample = SCRATCH / "sample.txt"
    sample.write_text("abc", encoding="utf-8")
    digest = store_module.checksum(sample)
    equal(digest, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "a readable file gets its real SHA-256")
    equal(store_module.checksum(SCRATCH / "not_there"), "",
          "an unreadable file gets no checksum rather than a made-up one")


def test_the_git_commit_is_recorded_or_empty() -> None:
    commit = store_module.git_commit(REPOSITORY)
    check(commit == "" or len(commit.split("-")[0]) == 40,
          f"a commit is a full sha or empty, never a guess: {commit!r}")
    equal(store_module.git_commit(SCRATCH / "not_a_checkout"), "",
          "a directory that is not a checkout reports no commit")


def test_the_database_path_follows_the_deployment() -> None:
    original = os.environ.get("XULAB_MEMORY", "")
    try:
        os.environ.pop("XULAB_MEMORY", None)
        import importlib
        importlib.reload(store_module)
        equal(store_module.database_path(), Path(hpc.PROJECT_ROOT) / ".xulab_memory.sqlite3",
              "with no override the memory sits at the top of the project root")
        os.environ["XULAB_MEMORY"] = str(SCRATCH / "elsewhere.sqlite3")
        equal(store_module.database_path(), SCRATCH / "elsewhere.sqlite3",
              "XULAB_MEMORY overrides it outright")
    finally:
        os.environ["XULAB_MEMORY"] = original
        import importlib
        importlib.reload(store_module)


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
