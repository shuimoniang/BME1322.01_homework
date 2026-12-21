"""Local, append-only case versions and human feedback; never consumed by evaluation."""

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from filelock import FileLock

from .phase11_archive import seal
from .phase11_audit import audit, materialize, repair
from .phase11_data import canonical
from .phase11_decision import run_path
from .phase11_transport import offline_judge


class VersionConflict(ValueError):
    pass


def branch(archive, did, policy):
    if policy == "audit" or did not in archive.band["ids"]:
        return dict(status="audit_only" if policy == "audit" else "outside_band", rounds=0)
    kb = archive.verify_knowledge()
    judge = None
    if policy == "controller":
        if archive.mode != "full":
            raise ValueError("Controller not registered on the visual baseline")
        judge = offline_judge
    result = run_path(
        archive.row(did),
        archive.source(did),
        archive.lock,
        kb,
        archive.band,
        judge,
        release=archive.verify_files,
    )
    result["basis"] = "frozen_prefix_replay" if judge else "local_expansion"
    return result


@dataclass(frozen=True)
class CaseState:
    key: str
    case_id: int
    batch_id: str
    run_id: str
    version: int
    parent: int | None
    protocol: str
    variant: str
    policy: str
    artifact: dict
    inspection: dict
    decision: dict
    excluded_ref_ids: list
    budget: dict
    change: dict


def make_state(arc, did, item, variant, policy, *, parent=None, change=None):
    key = seal([arc.run, arc.fold, did, variant, policy])
    inspected = audit(arc, did, item)
    choice = dict(status="blocked_evidence", rounds=0) if inspected["block"] else branch(arc, did, policy)
    budget = dict(
        k=arc.lock["k"],
        automatic_list_frozen=True,
        additional_slots=0,
        external_attempts=0,
        round_limit=2,
        rounds=choice["rounds"],
        exceptional=bool(inspected["block"] or choice["status"] == "unresolved"),
        request_human=choice["status"] in ("early", "cap"),
    )
    return CaseState(
        key,
        did,
        arc.fold,
        arc.run,
        1 if parent is None else parent + 1,
        parent,
        arc.body["protocol"],
        variant,
        policy,
        item,
        inspected,
        choice,
        (change or {}).get("excluded_ref_ids", []),
        budget,
        change or {},
    )


class CaseStore:
    """Per-case exclusion with short SQLite commits for versions, audit events and receipts."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS versions(
                subject TEXT NOT NULL, version INTEGER NOT NULL, state TEXT NOT NULL, sha TEXT NOT NULL,
                PRIMARY KEY(subject,version));
              CREATE TABLE IF NOT EXISTS trace(
                seq INTEGER PRIMARY KEY, subject TEXT NOT NULL, version INTEGER NOT NULL,
                created REAL NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL);
              CREATE INDEX IF NOT EXISTS case_traces ON trace(subject,seq);
              CREATE TABLE IF NOT EXISTS feedback(
                subject TEXT NOT NULL, receipt TEXT NOT NULL, parent INTEGER NOT NULL, created REAL NOT NULL,
                request TEXT NOT NULL, result TEXT NOT NULL, PRIMARY KEY(subject,receipt));
              CREATE TABLE IF NOT EXISTS claims(
                subject TEXT NOT NULL, parent INTEGER NOT NULL, receipt TEXT NOT NULL,
                PRIMARY KEY(subject,parent));
              CREATE TRIGGER IF NOT EXISTS no_version_update BEFORE UPDATE ON versions
                BEGIN SELECT RAISE(ABORT,'immutable version'); END;
              CREATE TRIGGER IF NOT EXISTS no_version_delete BEFORE DELETE ON versions
                BEGIN SELECT RAISE(ABORT,'immutable version'); END;
            """)

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def event(db, key, v, kind, data):
        db.execute(
            "INSERT INTO trace(subject,version,created,kind,content) VALUES(?,?,?,?,?)",
            (key, v, time.time(), kind, canonical(data)),
        )

    def append(self, db, state):
        key, v = state.key, state.version
        data = asdict(state)
        db.execute("INSERT INTO versions VALUES(?,?,?,?)", (key, v, canonical(data), seal(data)))
        self.event(db, key, v, "version_saved", dict(sha=seal(data), parent=state.parent))
        self.event(db, key, v, "evidence_audit", state.inspection)
        for i, action in enumerate(state.decision.get("actions", [])):
            self.event(db, key, v, "action", dict(t=i, decision=action, prefix=state.decision["hashes"][i]))
            if i < state.decision["rounds"]:
                h = state.decision["history"][i + 1]
                self.event(
                    db,
                    key,
                    v,
                    "observation",
                    dict(t=i + 1, refs=h["refs"], cards=[c["chunk_id"] for c in h["cards"]], p=h["p"]),
                )
        self.event(db, key, v, "stopped", dict(status=state.decision["status"], budget=state.budget))

    @staticmethod
    def unpack(row):
        state = json.loads(row["state"])
        if (
            seal(state) != row["sha"]
            or state["key"] != row["subject"]
            or state["version"] != row["version"]
        ):
            raise ValueError("Damaged persisted version")
        return state

    def subject_lock(self, key):
        return FileLock(str(self.path) + "." + seal(key) + ".lock", timeout=20)

    def start(self, arc, did, *, variant="observed", policy="fixed", candidate=None):
        if (
            policy not in ("audit", "fixed", "controller")
            or (policy == "controller" and arc.mode != "full")
            or (candidate is None) != (variant == "observed")
        ):
            raise ValueError("Invalid study scope")
        item = materialize(arc, did) if candidate is None else candidate
        key = seal([arc.run, arc.fold, did, variant, policy])
        with self.subject_lock(key):
            with self.connect() as db:
                prev = db.execute("SELECT * FROM versions WHERE subject=? AND version=1", (key,)).fetchone()
            if prev:
                if self.unpack(prev)["artifact"] != item:
                    raise VersionConflict("Evidence changed under the same identity")
            else:
                state = make_state(arc, did, item, variant, policy)
                with self.connect(write=True) as db:
                    self.append(db, state)
        return key

    def read(self, key):
        with self.connect() as db:
            versions = [
                self.unpack(r)
                for r in db.execute("SELECT * FROM versions WHERE subject=? ORDER BY version", (key,))
            ]
            if not versions:
                raise KeyError("Unknown case")
            trace = [
                dict(
                    seq=r["seq"],
                    version=r["version"],
                    at=r["created"],
                    kind=r["kind"],
                    content=json.loads(r["content"]),
                )
                for r in db.execute("SELECT * FROM trace WHERE subject=? ORDER BY seq", (key,))
            ]
            feedback = [
                dict(
                    receipt=r["receipt"],
                    parent=r["parent"],
                    at=r["created"],
                    request=json.loads(r["request"]),
                    result=json.loads(r["result"]),
                )
                for r in db.execute("SELECT * FROM feedback WHERE subject=? ORDER BY rowid", (key,))
            ]
        return dict(
            state=versions[-1],
            automatic_v1=versions[0],
            versions=versions,
            trace=trace,
            report_history=[
                dict(
                    version=r["version"],
                    report=r["artifact"].get("report"),
                    blocked=r["inspection"]["block"],
                )
                for r in versions
            ],
            human_feedback_history=feedback,
        )

    def feedback(
        self, arc, key, *, parent, receipt, kind, source, defect=None, note="", verdict=None, issue=None
    ):
        if (
            not receipt
            or len(receipt) > 100
            or len(note) > 500
            or type(parent) is not int
            or parent < 1
            or source not in ("simulated", "team_review")
            or kind not in ("confirm_defect", "accept", "escalate", "uncertain", "assessment")
            or (kind == "assessment" and verdict not in ("benign", "malignant", "uncertain"))
            or (kind != "assessment" and (verdict is not None or issue is not None))
            or issue not in (None, "input", "retrieve", "compare", "score", "expand", "handoff")
            or (kind == "confirm_defect") != bool(defect)
        ):
            raise ValueError("Invalid feedback")
        request = dict(parent=parent, kind=kind, source=source, defect=defect, note=note)
        if kind == "assessment":
            request.update(verdict=verdict, issue=issue)
        with self.subject_lock(key):
            with self.connect() as db:
                prev = db.execute(
                    "SELECT * FROM versions WHERE subject=? ORDER BY version DESC LIMIT 1", (key,)
                ).fetchone()
                seen = db.execute(
                    "SELECT * FROM feedback WHERE subject=? AND receipt=?", (key, receipt)
                ).fetchone()
                claimed = db.execute(
                    "SELECT 1 FROM claims WHERE subject=? AND parent=?", (key, parent)
                ).fetchone()
            if prev is None:
                raise KeyError("Unknown case")
            state = self.unpack(prev)
            if state["run_id"] != arc.run or state["batch_id"] != arc.fold:
                raise VersionConflict("Incorrect authority")
            if kind == "assessment" and (
                state["inspection"]["block"] or audit(arc, state["case_id"], state["artifact"])["block"]
            ):
                raise ValueError("Cannot assess a blocked artifact")
            if state["variant"] != "observed" and source != "simulated":
                raise ValueError("Injected cases must remain visibly simulated")
            if seen is not None:
                if seen["request"] != canonical(request):
                    raise VersionConflict("Receipt used for different feedback")
                return json.loads(seen["result"])
            if state["version"] != parent:
                raise VersionConflict("Superseded version")
            outcome = dict(receipt=receipt, version=parent, status="recorded", physical_calls=0)
            new = None
            attempted = False
            if kind == "confirm_defect":
                if claimed:
                    raise VersionConflict("This parent has already been handled")
                inspection = audit(arc, state["case_id"], state["artifact"])
                prior = state["inspection"]["defects"]
                restored_source = (
                    defect == "source_unavailable"
                    and prior == ["source_unavailable"]
                    and not inspection["defects"]
                )
                if not restored_source and (
                    not inspection["repairable"] or inspection["root_cause"] != defect
                ):
                    outcome.update(status="refused_unverified")
                else:
                    attempted = True
                    # A per-case lock covers verification, never a database-wide writer lock.
                    # All work here is local and side-effect free until the atomic commit.
                    try:
                        restored, change = repair(
                            arc, state["case_id"], state["artifact"], defect, prior_defects=prior
                        )
                        change.update(receipt=receipt, defect=defect, feedback_source=source)
                        new = make_state(
                            arc,
                            state["case_id"],
                            restored,
                            state["variant"],
                            state["policy"],
                            parent=parent,
                            change=change,
                        )
                        if new.inspection["block"]:
                            new = None
                            raise ValueError("Sources became unavailable")
                    except (ValueError, KeyError, OSError, IndexError, TypeError, sqlite3.Error) as exc:
                        outcome.update(status="failed_unverified_source", failure=type(exc).__name__)
                    else:
                        outcome.update(version=new.version, status="repaired")
            with self.connect(write=True) as db:
                if (
                    db.execute("SELECT max(version) FROM versions WHERE subject=?", (key,)).fetchone()[0]
                    != parent
                ):
                    raise VersionConflict("Another version was committed")
                self.event(
                    db, key, parent, "human_feedback", dict(receipt=receipt, source=source, kind=kind)
                )
                if attempted:
                    db.execute("INSERT INTO claims VALUES(?,?,?)", (key, parent, receipt))
                    self.event(db, key, parent, "replay_claimed", dict(receipt=receipt, defect=defect))
                if new:
                    self.event(db, key, parent, "targeted_replay", new.change)
                    self.append(db, new)
                self.event(db, key, parent, "feedback_complete", outcome)
                db.execute(
                    "INSERT INTO feedback VALUES(?,?,?,?,?,?)",
                    (key, receipt, parent, time.time(), canonical(request), canonical(outcome)),
                )
            return outcome
