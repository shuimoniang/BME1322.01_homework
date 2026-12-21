"""Network-free integration tests for trusted replay, versioning and the blind API."""

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from skinguard import retrieval
from skinguard.api import create_app
from skinguard.phase11_archive import seal
from skinguard.phase11_audit import audit, materialize, repair
from skinguard.phase11_fit import FUS, MAIN, NUM, RAG, RAW
from skinguard.phase11_injection import FAULTS, expected_steps, grade, inject, summarize
from skinguard.phase11_workflow import CaseStore, VersionConflict


class Source:
    def __init__(self, folder):
        self.run = "fake-seal"
        self.body = dict(protocol="fixture-1")
        self.sha = "fixture-hash"
        self.queue = "queue"
        self.mode = "full"
        self.fold = "cv1"
        self.folder = folder
        self.library = set(range(1, 13))
        self.band = dict(ids=[97], center=0.5, width=0.1)
        self.refs_calls = 0
        self.reverified = []
        self.fail = False
        self.lock = dict(
            fit_indices=list(range(1, 13)),
            k=1,
            n_neg=2,
            main=MAIN,
            op={
                MAIN: dict(threshold=-0.1),
                NUM: dict(threshold=0.2),
                RAG: dict(threshold=0.0),
                RAW: dict(threshold=0.4),
                "Round1": dict(threshold=0.1),
                "Round2": dict(threshold=0.2),
            },
            linear={
                FUS: dict(weights=[1.0, 0.1], intercept=0.0),
                "Round1": dict(weights=[1.0, 0.0, 0.0], intercept=0.0),
                "Round2": dict(weights=[1.0, 0.0, 0.0, 0.0], intercept=0.0),
            },
            cal={a: dict(delta={"12": v}) for a, v in [(MAIN, 0.1), ("Round1", 0.0), ("Round2", 0.0)]},
        )
        self.rows = {
            i: dict(
                id=i,
                main=MAIN,
                rank=i - 96,
                initial_negative=True,
                selected={MAIN: i == 97},
                positive={MAIN: True},
                score={MAIN: 0.0, NUM: 0.0, RAW: 0.1, RAG: 1.0},
                est="12",
                prob={MAIN: 0.5, NUM: 0.5},
                conflict=True,
                ood_warning=True,
                unstable=True,
                fold=self.fold,
                drift=0.0,
                refs=[1, 2, 3, 4],
                sim=[0.7, 0.8, 0.6, 0.5],
                forbidden_truth="MUST NEVER APPEAR",
            )
            for i in (97, 98)
        }
        self.folder.mkdir(exist_ok=True)
        (folder / "knowledge").mkdir(exist_ok=True)
        retrieval.build(folder / "knowledge")

    def source(self, did):
        return dict(refs=list(range(1, 13)), similarities=[0.7, 0.8, 0.6, 0.5] + [0.4] * 8)

    def row(self, did):
        return self.rows[did]

    def target(self, did, verify=False):
        self.row(did)
        return dict(id=did, sha=f"test{did}", crop_sha=f"cropped{did}")

    def verify_knowledge(self):
        from skinguard.phase11_decision import PreparedKnowledge

        return PreparedKnowledge(self.folder / "knowledge")

    def verify_files(self, did, count=4):
        if getattr(self, "missing", False):
            raise OSError("Image unavailable")
        return True

    def view(self, did, original=False):
        return b"jpeg"

    def references(self, did, recalculate=False):
        if recalculate:
            self.refs_calls += 1
            if self.fail:
                raise ValueError("Untrusted source")
        return [
            dict(id=i, role=i % 2, similarity=s, sha=f"ref{i}")
            for i, s in zip([1, 2, 3, 4], [0.7, 0.8, 0.6, 0.5])
        ]

    def directions(self, did, *, verify=()):
        self.reverified.extend(verify)
        return [
            dict(key="a", direction="forward", a=-0.25, b=-1.25),
            dict(key="b", direction="swap", a=-1.25, b=-0.25),
        ]

    def revalidate_visual(self, did):
        return 0.0, "12"


@pytest.fixture
def archive(tmp_path):
    return Source(tmp_path / "batch")


def book(tmp_path):
    return CaseStore(tmp_path / "state.sqlite")


@pytest.mark.parametrize("kind", FAULTS)
def test_isolated_faults_and_minimal_replay(kind, archive, tmp_path):
    pristine = materialize(archive, 97)
    spec = dict(
        original=seal(pristine),
        id=97,
        fold="cv1",
        preserved_queue="queue",
        kind=kind,
        steps=expected_steps(97, kind),
    )
    r = grade(archive, spec, book(tmp_path))
    assert r["observed"] == [kind] and r["restored"]
    assert not r["v1_overwritten"] and not r["unexpected_scoring"]
    assert pristine == materialize(archive, 97)
    if kind == "ab_missing":
        assert archive.reverified == [1] and archive.refs_calls == 0
    elif kind == "report_mismatch":
        assert archive.reverified == [] and archive.refs_calls == 0
    else:
        assert archive.reverified == [0, 1] and archive.refs_calls == 1
    assert not summarize([r])["passed"]


def test_missing_original_is_safe_and_cannot_freeze_new_predictions(archive, tmp_path):
    db = book(tmp_path)
    orig = materialize(archive, 97)
    bad = inject(archive, 97, orig, "foreign_ref")
    k = db.start(archive, 97, candidate=bad, variant="shadow")
    archive.fail = True
    kwargs = dict(parent=1, receipt="r1", source="simulated", kind="confirm_defect", defect="foreign_ref")
    r = db.feedback(archive, k, **kwargs)
    assert r["status"] == "failed_unverified_source" and r["physical_calls"] == 0
    assert db.feedback(archive, k, **kwargs) == r
    with pytest.raises(VersionConflict):
        db.feedback(archive, k, **dict(kwargs, receipt="new-attempt"))
    stored = book(tmp_path).read(k)
    assert stored["state"]["version"] == 1 and stored["state"]["artifact"] == bad
    assert archive.refs_calls == 1 and len(stored["report_history"]) == 1
    assert stored["state"]["decision"]["status"] == "blocked_evidence"


def test_simultaneous_corrections_one_replay_and_real_reopen(archive, tmp_path):
    db = book(tmp_path)
    bad = inject(archive, 97, materialize(archive, 97), "duplicate_ref")
    k = db.start(archive, 97, candidate=bad, variant="shadow")

    def submit(receipt):
        try:
            return db.feedback(
                archive,
                k,
                parent=1,
                source="simulated",
                receipt=receipt,
                kind="confirm_defect",
                defect="duplicate_ref",
            )
        except VersionConflict:
            return None

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(submit, ["left", "right"]))
    assert results.count(None) == 1
    success = next(r for r in results if r)
    assert submit(success["receipt"]) == success and archive.refs_calls == 1
    v = book(tmp_path).read(k)
    assert v["state"]["version"] == 2 and v["automatic_v1"]["artifact"] == bad
    assert v["state"]["artifact"] == materialize(archive, 97)
    assert v["state"]["decision"]["status"] == "cap" and v["state"]["budget"]["request_human"]
    assert len(v["human_feedback_history"]) == 1 and len(v["report_history"]) == 2
    assert [x["kind"] for x in v["trace"]].count("replay_claimed") == 1
    assert v["state"]["budget"]["additional_slots"] == 0
    with pytest.raises(sqlite3.IntegrityError), db.connect(write=True) as conn:
        conn.execute("DELETE FROM versions WHERE subject=?", (k,))


def test_warning_is_not_proof_and_no_unilateral_score_change(archive, tmp_path):
    db = book(tmp_path)
    k = db.start(archive, 98)
    original = materialize(archive, 98)
    alerts = audit(archive, 98, original)
    assert not alerts["block"] and alerts["warnings"] == ["ood_warning", "conflict", "unstable"]
    b = db.feedback(
        archive,
        k,
        parent=1,
        receipt="x",
        source="team_review",
        kind="confirm_defect",
        defect="report_mismatch",
    )
    assert b["status"] == "refused_unverified" and db.read(k)["state"]["version"] == 1
    assert db.read(k)["state"]["decision"]["status"] == "outside_band"
    with pytest.raises(VersionConflict):
        db.feedback(archive, k, parent=1, receipt="x", source="team_review", kind="accept")
    bad = deepcopy(original)
    bad["prediction"]["probability"] = 0.912
    assert audit(archive, 98, bad)["defects"] == ["prediction_mismatch"]
    restored, _ = repair(archive, 98, bad, "prediction_mismatch")
    assert restored == original
    with pytest.raises(ValueError):
        repair(archive, 98, dict(bad, run_id="wrong"), "prediction_mismatch")
    assert archive.reverified == [] and archive.refs_calls == 0


def test_blind_and_historical_surfaces_are_separate(archive, tmp_path):
    app = create_app(tmp_path, agent_only=True, authority=archive)
    c = TestClient(app, client=("127.0.0.1", 50000))
    remote = TestClient(app, client=("192.0.2.3", 50000))
    assert remote.get("/api/phase10/agent/queue", headers={"Host": "localhost"}).status_code == 403
    root = "/api/phase10/agent"
    for route in (
        "/api/phase10",
        "/phase10_assets/ddi_test_predictions.csv",
        "/api/phase10/human_review/export",
        "/static/phase10.html",
        "/api/phase7_full_evidence_review/0/1",
        "/openapi.json",
    ):
        assert c.get(route).status_code == 404
    assert c.get(root + "/queue", headers={"Origin": "https://elsewhere.invalid"}).status_code == 403
    queue = c.get(root + "/queue")
    assert queue.status_code == 200 and "MUST NEVER APPEAR" not in queue.text
    assert c.post(root + "/run", json={"case_id": 77}).status_code == 404
    assert c.post(root + "/run", json={"case_id": 97, "y": True}).status_code == 422
    got = c.post(root + "/run", json={"case_id": 97, "scenario": "simulated_duplicate"})
    assert got.status_code == 200 and "MUST NEVER APPEAR" not in got.text
    s = got.json()["data"]["state"]
    k = s["key"]
    assert s["inspection"]["defects"] == ["duplicate_ref"]
    assert "probability" not in got.text and "rank" not in got.text and "selected" not in got.text
    assert c.get(f"{root}/image/{k}/target").status_code == 404
    assert c.get(f"{root}/image/{k}/ref-5").status_code == 404
    f = dict(
        key=k, parent=1, receipt="x", source="simulated", kind="confirm_defect", defect="duplicate_ref"
    )
    assert c.post(root + "/feedback", json=dict(f, source="team_review")).status_code == 422
    assert c.post(root + "/feedback", json=dict(f, probability=1.0)).status_code == 422
    assert c.post(root + "/feedback", json=f).json()["data"]["receipt"]["status"] == "repaired"
    assert c.post(root + "/feedback", json=f).status_code == 200
    assert c.post(root + "/feedback", json=dict(f, receipt="y")).status_code == 409
    assert c.get(f"{root}/image/{k}/ref-12").status_code == 200
    assert c.get(f"{root}/image/{k}/ref-13").status_code == 404
    assert "MUST NEVER APPEAR" not in c.get(f"{root}/trace/{k}").text
    assert c.get(f"{root}/trace/{k}").json()["data"]["state"]["version"] == 2
    normal = TestClient(create_app(tmp_path))
    assert normal.get("/api/phase10").status_code == 404
    assert normal.get("/phase10_assets/ddi_test_predictions.csv").status_code == 404
    with pytest.raises(ValueError):
        create_app(tmp_path, historical=True, agent_only=True)


def test_propagated_reference_and_independent_fault(archive):
    from skinguard.phase11_audit import report, warnings

    pristine = materialize(archive, 97)
    bad = inject(archive, 97, pristine, "duplicate_ref")
    bad["report"] = report(bad, warnings(archive.row(97)))
    r = audit(archive, 97, bad)
    assert r["defects"] == ["duplicate_ref", "report_mismatch"] and r["root_cause"] == "duplicate_ref"
    fixed, _ = repair(archive, 97, bad, "duplicate_ref")
    assert fixed == pristine
    bad["target"]["sha"] = "wrong-file"
    assert not audit(archive, 97, bad)["repairable"]
    with pytest.raises(ValueError):
        repair(archive, 97, bad, "duplicate_ref")


def test_unavailable_physical_source_blocks_new_run_and_existing_history(archive, tmp_path):
    app = create_app(tmp_path, agent_only=True, authority=archive)
    c = TestClient(app, client=("127.0.0.1", 5432))
    root = "/api/phase10/agent"
    s = c.post(root + "/run", json=dict(case_id=97)).json()["data"]["state"]
    k = s["key"]
    assert c.get(f"{root}/image/{k}/ref-1").status_code == 200
    archive.missing = True
    assert c.get(f"{root}/image/{k}/ref-1").status_code == 404
    assert "probability" not in c.get(f"{root}/trace/{k}").text
    assert "probability" not in c.get(f"{root}/queue").text
    s = c.post(root + "/run", json=dict(case_id=98)).json()["data"]["state"]
    assert s["inspection"]["block"] and s["decision"]["status"] == "blocked_evidence"
    assert "prediction" not in s["artifact"]
    internal = app.state.case_store.read(s["key"])["automatic_v1"]
    assert internal["inspection"]["block"] and "prediction" in internal["artifact"]
    assert internal["budget"]["exceptional"] and internal["budget"]["external_attempts"] == 0


def test_unavailable_v1_can_be_recovered_only_after_real_source_returns(archive, tmp_path):
    db = book(tmp_path)
    archive.missing = True
    key = db.start(archive, 97)
    args = dict(kind="confirm_defect", source="team_review", parent=1, defect="source_unavailable")
    assert db.feedback(archive, key, receipt="bad", **args)["status"] == "refused_unverified"
    archive.missing = False
    assert db.feedback(archive, key, receipt="verified", **args)["status"] == "repaired"
    item = db.read(key)
    assert item["automatic_v1"]["inspection"]["block"] and not item["state"]["inspection"]["block"]
    assert item["state"]["version"] == 2 and archive.reverified == [0, 1]
    assert item["state"]["change"]["physical_calls"] == 0
