import json
import random

import pytest

from skinguard import phase11_decision as d
from skinguard import phase11_evaluation as e


@pytest.fixture
def sample(monkeypatch):
    def retrieve(root, query):
        return {
            "status": "ok",
            "cards": [
                dict(
                    chunk_id=f"card{i}",
                    canonical_url="https://example.org",
                    title="general",
                    text_hash="hash",
                    short_summary=f"knowledge {i}",
                    may_modify_numeric_risk=False,
                )
                for i in range(4)
            ],
        }

    monkeypatch.setattr(d.retrieval, "retrieve", retrieve)
    refs = list(range(1, 13))
    sims = [0.9, 0.6, 0.8, 0.5, 0.7, 0.4, 0.6, 0.3, 0.5, 0.2, 0.4, 0.1]
    row = dict(
        id=99,
        fold="fold0",
        main=d.MAIN,
        initial_negative=True,
        refs=refs[:4],
        sim=sims[:4],
        prob={d.MAIN: 0.5, d.NUM: 0.3},
        positive={d.MAIN: False},
        score={d.NUM: -1.0, d.RAG: 0.2},
        est="12",
        conflict=False,
        ood_warning=False,
        unstable=False,
        drift=0.1,
        truth="secret truth",
        image_path="secret image",
    )
    source = dict(refs=refs, similarities=sims)
    lock = dict(
        fit_indices=refs,
        linear={f"Round{t}": dict(weights=[0.0] * (2 + t), intercept=0.0) for t in (1, 2)},
        cal={f"Round{t}": dict(delta={"12": 0.0}) for t in (1, 2)},
        op={f"Round{t}": dict(threshold=0.0) for t in (1, 2)},
    )
    band = dict(center=0.5, width=0.1, ids=[99])
    return row, source, lock, band


def test_band_zero_ties_and_boundary():
    rows = [dict(id=i, initial_negative=True, main="m", prob={"m": 0.5}) for i in range(10, 0, -1)]
    rows.append(dict(id=0, initial_negative=False, main="m", prob={"m": 0.9}))
    assert d.band(rows, 0) == dict(center=None, width=None, ids=[])
    assert d.band(rows, 1) == dict(center=0.5, width=0.0, ids=[1, 2])
    assert d.in_band(0.5, dict(center=0.5, width=0.0))
    assert not d.in_band(0.50001, dict(center=0.5, width=0.0))
    with pytest.raises(ValueError):
        d.band(rows, 11)


def test_expand_adds_distinct_panels_and_knowledge_never_changes_score(sample, monkeypatch):
    row, src, lock, _ = sample
    s0 = d.initial(row)
    s1 = d.expand(s0, row["id"], src, lock, None)
    s2 = d.expand(s1, row["id"], src, lock, None)
    assert s1["refs"] == src["refs"][:8] and s2["refs"] == src["refs"]
    assert len(set(s2["refs"])) == 12
    assert s1["delta"] == pytest.approx([0.3])
    assert s2["delta"] == pytest.approx([0.3, 0.3])
    assert len({c["chunk_id"] for c in s2["cards"]}) == 4
    monkeypatch.setattr(d, "knowledge", lambda *args: [dict(chunk_id="other", short_summary="different")])
    changed = d.expand(s0, row["id"], src, lock, None)
    assert changed["p"] == s1["p"] and changed["positive"] == s1["positive"]
    with pytest.raises(ValueError):
        d.expand(s2, row["id"], src, lock, None)
    bad = dict(src, refs=src["refs"][:7] + [1] + src["refs"][8:])
    with pytest.raises(ValueError):
        d.expand(s0, row["id"], bad, lock, None)


def test_paths_prefix_and_blind_judge(sample):
    row, src, lock, band = sample
    fixed = d.run_path(row, src, lock, None, band)
    assert fixed["status"] == "cap" and fixed["rounds"] == 2
    messages = []

    def judge(msg):
        view = json.loads(msg[-1]["content"])
        messages.append(view)
        assert "secret" not in str(msg)
        assert len(view["probability_history"]) == view["round"] + 1
        assert len(view["similarity_pos"]) == 2 * (view["round"] + 1)
        assert "id" not in view and "truth" not in view
        return "key", dict(action="continue", reason="boundary"), False

    paired = d.run_path(row, src, lock, None, band, judge=judge, reference=fixed)
    assert paired["status"] == "cap" and paired["hashes"] == fixed["hashes"]
    assert [m["round"] for m in messages] == [0, 1]
    early = d.run_path(
        row,
        src,
        lock,
        None,
        band,
        judge=lambda msg: ("key", dict(action="refer", reason="boundary"), False),
        reference=fixed,
    )
    assert early["status"] == "early" and early["rounds"] == 0
    assert len(early["history"]) == 1 and early["hashes"] == fixed["hashes"][:1]


def test_exit_and_invalid_actions(sample):
    row, src, lock, band = sample
    lock["linear"]["Round1"]["intercept"] = 3.0
    exited = d.run_path(row, src, lock, None, band)
    assert exited["status"] == "exit" and exited["rounds"] == 1
    assert d.target_label(exited) is False
    for decision in (
        dict(action="refer", reason="stable"),
        dict(action="refer", reason="conflict"),
        dict(action="diagnose", reason="boundary"),
        dict(action="continue", reason="boundary", score=1),
    ):
        result = d.run_path(row, src, lock, None, band, judge=lambda msg: ("key", decision, False))
        assert result["status"] == "unresolved" and result["early"] is None
        assert d.target_label(result) is None
    with pytest.raises(ValueError):
        d.run_path(row, src, lock, None, dict(band, ids=[]))
    with pytest.raises(ValueError):
        d.run_path(row, src, lock, None, dict(band, center=0.9))


def test_matching_time_and_deficit():
    def record(id_, hashes, margins, early):
        return dict(
            id=id_,
            fold="f",
            band=dict(center=0.5),
            Y=True,
            a=dict(hashes=list(range(hashes)), rounds=hashes, history=[dict(p=p) for p in margins]),
            b=dict(early=early is not None, rounds=early or 0),
        )

    rows = [record(1, 2, [0.49, 0.49], 1), record(2, 1, [0.5], 0), record(3, 1, [0.51], None)]
    times, deficit = e.matched(rows)
    assert times == [1, 0, None] and deficit == 0
    for seed in range(5):
        times, deficit = e.matched(rows, random.Random(seed))
        assert sum(t == 0 for t in times) == 1
        assert sum(t == 1 for t in times) + deficit == 1
    times, deficit = e.matched([record(1, 1, [0.5], 1)])
    assert times == [None] and deficit == 1


def test_policy_scoring_and_acceptance():
    rows = [dict(Y=y, a=dict(rounds=2)) for y in [True, True, False, False]]
    score = e.score_policy(rows, [0, None, 1, None])
    assert (score["tp"], score["fp"], score["fn"], score["tn"]) == (1, 1, 1, 1)
    assert score["saved_rounds"] == 3 and score["rounds_A"] == 8
    assert score["saved_fraction"] == pytest.approx(3 / 8)
    with pytest.raises(ValueError):
        e.score_policy(rows, [2, None, None, None])
    good = dict(precision=0.8, recall=0.5, saved_fraction=0.2, extra_rate=0.1, tp=4)
    assert e.acceptance(good, dict(deficit=0, tp=3), True)["candidate"]
    assert not e.acceptance(good, dict(deficit=1, tp=3), True)["candidate"]
    assert not e.acceptance(good, dict(deficit=0, tp=4), True)["candidate"]
    assert not e.acceptance(dict(good, precision=None), dict(deficit=0, tp=3), True)["candidate"]


def test_future_fixed_failure_does_not_suppress_an_early_decision(sample, monkeypatch, tmp_path):
    from skinguard.phase11_benchmark import verify_snapshot
    from skinguard.phase11_data import canonical, digest, read_json

    row, src, lock, _ = sample
    row["prob"]["Round1"] = 0.5
    src["refs"] = src["refs"][:8]
    lock.update(fold="fold0", k=1, main=d.MAIN, fit_library=digest(canonical({}).encode()))
    rows = [row]
    snap = verify_snapshot(dict(lock=lock, rows=rows, run_id=digest(canonical([lock, rows]).encode())))
    monkeypatch.setattr(d, "WORK", tmp_path)
    (tmp_path / "full" / "fold0").mkdir(parents=True)
    actions = []

    def judge(msg):
        actions.append(msg)
        return "key", dict(action="refer", reason="boundary"), False

    d.experiment(snap, dict(parts={}, rows={"99": src}), "full", judge=judge)
    folder = tmp_path / "full" / "fold0"
    a = read_json(folder / "arm_A.json")["records"][0]
    b = read_json(folder / "arm_B.json")["records"][0]
    assert a["status"] == "unresolved" and d.target_label(a) is None and a["rounds"] == 1
    assert b["status"] == "early" and len(actions) == 1
    metrics = e.compare([dict(a=a, b=b, Y=None, truth=False)], reps=3)
    assert metrics["complete_pairs"] == 0 and metrics["all_observed_early"] == 1
    assert not metrics["gate"]["candidate"]


def test_offline_missing_judge_seals_only_separate_diagnostics(sample, tmp_path, monkeypatch):
    from skinguard.phase11_data import canonical, digest, read_json

    row, src, lock, b = sample
    row["prob"].update(Round1=0.5, Round2=0.5)
    lock.update(fold="fold0", k=1, main=d.MAIN, fit_library=digest(canonical({}).encode()))
    rows = [row]
    snap = dict(lock=lock, rows=rows, run_id=digest(canonical([lock, rows]).encode()))
    monkeypatch.setattr(d, "WORK", tmp_path)
    folder = tmp_path / "full" / "fold0"
    folder.mkdir(parents=True)
    partial = folder / "arm_B.partial.json"
    partial.write_text("still resumable")
    source = dict(parts={}, rows={"99": src})
    d.experiment(snap, source, "full", judge=lambda msg: ("missing", None, False), finalize_incomplete=True)
    assert not (folder / "arm_B.json").exists() and partial.read_text() == "still resumable"
    _, pack, _ = e.load_arm(snap, folder, "B", source, True)
    assert pack[0]["status"] == "unresolved" and pack[0]["early"] is None
    assert read_json(folder / "arm_B.incomplete.json")["incomplete_snapshot"]
    with pytest.raises(FileNotFoundError):
        e.load_arm(snap, folder, "B", source)


def test_knowledge_snapshot_is_verified_on_reuse(tmp_path):
    root = tmp_path / "knowledge"
    receipt, kb = d.prepare_knowledge(root)
    assert len(kb.results) == 2 and receipt["ordered_sha"]
    assert d.knowledge(kb, 1, set()) and d.knowledge(kb, 2, set())
    path = root / "corpus.json"
    path.write_text("[]", encoding="utf8")
    with pytest.raises(ValueError):
        d.prepare_knowledge(root)
    assert path.read_text() == "[]"
