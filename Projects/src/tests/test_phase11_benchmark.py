"""All training tests use small synthetic arrays. No real inputs or API calls."""

import numpy as np
import pandas as pd
import pytest

from skinguard import phase11_benchmark as bench
from skinguard import phase11_data as data
from skinguard import phase11_fit as fit
from skinguard.phase11_collect import payload, plan, reference_rows
from skinguard.phase11_metrics import bootstrap, classify, pair_table


def synthetic():
    rng = np.random.default_rng(123)
    n = 360
    df = pd.DataFrame(
        dict(
            DDI_ID=np.arange(1, n + 1),
            y=np.tile([0, 0, 1, 0, 1], n // 5),
            skin_str=np.tile(["12", "34", "56"], n // 3),
        )
    )
    df["split"] = np.where(df.index < 90, "test", "train")
    df["is_cal45"] = (df.index >= 90) & (df.index < 135)
    df["disease"] = "not predictive"
    a = dict(ddi_ids=df.DDI_ID.to_numpy(), ita=rng.normal(size=n), ita_group=np.repeat("12", n))
    a.update({k: rng.normal(size=(n, 5)) for k in fit.FEATURES})
    return df, a


def test_outer_label_blinding_and_nested_design(tmp_path, monkeypatch):
    df, a = synthetic()
    for mod in (bench, fit):
        monkeypatch.setattr(mod, "WORK", tmp_path)
    data.save_json(tmp_path / "features.json", dict(sha="test", images={str(k): str(k) for k in df.DDI_ID}))
    splits = list(data.design(df))
    lib = plan(df, a)
    for name, f, c, d, e, inner in splits:
        assert set(np.r_[f, c, d, e]) == set(df.index)
        if name == "test90":
            assert set(d) == set(df.index[df.is_cal45])
        for part in lib[name]["parts"].values():
            assert not set(part["targets"]) & set(part["library"])
            assert set(part["library"]) <= set(a["ddi_ids"][f])
        for u, v in inner:
            assert set(u) | set(v) == set(f)
            assert not set(u) & set(v)
        for key, record in lib[name]["rows"].items():
            assert int(key) not in record["refs"]
            assert len(set(record["refs"])) == 12
            assert set(record["refs"]) <= set(lib[name]["parts"][record["part"]]["library"])
    # Data partition is fixed before the evaluation-label perturbation.
    split = splits[0]
    name, f, c, d, e, inner = split
    signals = np.random.default_rng(71).normal(size=(len(df), 3))
    signals[:, 0] = signals[:, 1:].mean(axis=1)

    def predict(frame):
        v, stamp = fit.fit_vision(frame, a, split, use_cache=False)
        return bench.freeze_rows(frame, a, split, lib[name], v, stamp, signals)

    first = predict(df)
    df.loc[e, "y"] = 1 - df.loc[e, "y"]
    df.loc[e, "skin_str"] = "private"
    df.loc[e, "disease"] = "changed"
    second = predict(df)
    assert first == second
    assert first["lock"]["k"] == first["lock"]["n_neg"] // 5
    for row in first["rows"]:
        assert all(k not in row for k in ("y", "disease", "skin_str", "malignant"))
        assert row["score"]["Null1"] == pytest.approx(row["score"][fit.MAIN])
        assert row["positive"][fit.MAIN] == (
            row["score"][fit.MAIN] >= first["lock"]["op"][fit.MAIN]["threshold"]
        )
    first["rows"][0]["id"] = -1
    with pytest.raises(ValueError):
        bench.verify_snapshot(first)


def test_k_and_threshold_edges():
    y = np.array([0, 0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.5, 0.7])
    lock = fit.operating_point(y, scores)
    assert lock["threshold"] == 0.5 and lock["spec"] == 0.8 and lock["sens"] == 1.0
    with pytest.raises(ValueError):
        fit.operating_point([0], [0.5])
    with pytest.raises(ValueError):
        fit.operating_point([0, 1], [0.5, np.nan])
    cal = fit.offsets(np.arange(11), np.zeros(11), np.array(["34"] * 10 + ["12"]))
    assert cal["delta"]["12"] == cal["delta"]["56"] == 0
    rows = [
        dict(id=i, score={"x": v}, initial_negative=i != 2)
        for i, v in [(2, 1.0), (3, 0.6), (1, 0.6), (8, np.nan)]
    ]
    assert bench.queue(rows, "x", 0) == []
    assert bench.queue(rows, "x", 1) == [1]
    assert bench.queue(rows, "x", 5) == [1, 3]


def test_references_exclude_targets_and_insufficient_pool():
    with pytest.raises(ValueError):
        reference_rows(np.eye(4), np.array([0, 0, 1, 1]), np.arange(4), 0, np.arange(4))
    with pytest.raises(ValueError):
        reference_rows(np.eye(4), np.array([0, 0, 1, 1]), np.arange(3), 3, np.arange(4))
    with pytest.raises(ValueError):
        payload(99, dict(refs=list(range(12)), similarities=[0.8] * 12), set(range(11)), {})


def test_paired_bootstrap_uses_within_fold_ranks():
    n = 60
    df = pd.DataFrame(
        dict(
            DDI_ID=np.arange(n),
            fold=np.repeat(["cv1", "cv2"], 30),
            y=np.tile([0, 1], 30),
            skin=np.tile(["12", "34", "56"], 20),
            initial_negative=True,
        )
    )
    for a in ("a", "b"):
        df["score_" + a] = np.repeat([0.0, 100.0], 30) + df.y
        df["prob_" + a] = df.y * 0.8 + 0.1
        df["positive_" + a] = df.y.astype(bool)
        df["selected_" + a] = df.index % 30 < 6
    assert classify(df, "a")["auroc"] == pytest.approx(1.0)
    assert pair_table(df, "a", ["b"])[0]["net"] == 0
    r = bootstrap(df, "a", ["b"], b=50)["a-vs-b"]
    assert r["auroc"]["ci95"] == [0.0, 0.0]
    assert r["hits"]["ci95"] == [0.0, 0.0]


def test_incomplete_fold_counts_all_e_and_does_not_fill_a_missing_score(tmp_path, monkeypatch):
    df, a = synthetic()
    for mod in (bench, fit):
        monkeypatch.setattr(mod, "WORK", tmp_path)
    data.save_json(tmp_path / "features.json", dict(sha="test", images={str(k): str(k) for k in df.DDI_ID}))
    split = list(data.design(df))[0]
    name, f, c, d, e, _ = split
    lib = plan(df, a)[name]
    v, _ = fit.fit_vision(df, a, split, use_cache=False)
    signals = np.random.default_rng(54).normal(size=(len(df), 3))
    signals[:, 0] = signals[:, 1:].mean(axis=1)
    signals[e[1]] = np.nan
    observed = np.isfinite(signals).all(axis=1)
    report = bench.incomplete_rows(df, a, split, lib, v, signals, observed)["payload"]
    assert len(report["rows"]) == len(e) and report["missing"] == 1 and report["fit_ready"]
    bad = report["rows"][1]
    assert not bad["selected"] and bad["automatic_score"] is None and bad["positive"] is None
    assert report["k"] == report["n_neg"] // 5
    for pool in (f, c, d):
        missing = observed.copy()
        missing[pool[0]] = False
        unavailable = bench.incomplete_rows(df, a, split, lib, v, signals, missing)["payload"]
        assert not unavailable["fit_ready"] and unavailable["missing"] == len(e)
        assert not any(x["selected"] for x in unavailable["rows"])


def test_metadata_identity_checked_before_loading_mutated_truth(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "DDI_ROOT", tmp_path)
    (tmp_path / "ddi_metadata.csv").write_text("malignant,DDI_ID\nFalse,1", encoding="utf8")
    with pytest.raises(ValueError, match="Metadata changed"):
        data.load_clean_split()


def test_single_cv_fold_uses_floor_for_bootstrap_even_without_other_folds():
    # Four initial negatives give K = 0 for an outer fold, but K = 1 for a holdout.
    df = pd.DataFrame(
        dict(
            DDI_ID=[1, 2, 3, 4],
            fold="cv1",
            y=[0, 1, 0, 1],
            skin=["12", "34", "56", "12"],
            initial_negative=True,
        )
    )
    for arm in ("a", "b"):
        df["score_" + arm] = df.y if arm == "a" else -df.y
        df["positive_" + arm] = df.y.astype(bool)
    assert bootstrap(df, "a", ["b"], 100)["a-vs-b"]["hits"]["ci95"] == [0.0, 0.0]
    df["fold"] = "test90"
    assert bootstrap(df, "a", ["b"], 100)["a-vs-b"]["hits"]["ci95"][1] == 1.0
