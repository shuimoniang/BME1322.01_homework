"""Synthetic end-to-end protocol rehearsal. Every artifact is rooted under pytest's temp directory."""

from contextlib import closing
from importlib import util

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from skinguard import phase11_archive as arch
from skinguard import phase11_benchmark as bench
from skinguard import phase11_collect as collect
from skinguard import phase11_data as data
from skinguard import phase11_decision as dec
from skinguard import phase11_evaluation as ev
from skinguard import phase11_fit as fit
from skinguard import phase11_injection as inj
from skinguard import phase11_metrics as metrics
from skinguard import phase11_release as release
from skinguard.phase11_pilot import posthoc
from skinguard import phase11_sampling as sampling
from skinguard import phase11_transport as tr
from skinguard.phase11_data import canonical, digest, read_json, save_json


def test_diagnostic_hypothesis_boundaries():
    df = pd.DataFrame.from_dict(
        {
            fit.MAIN: dict(
                captured_fn=10,
                gap=0.12,
                worst=0.6,
                auroc=0.78,
                sensitivity=0.65,
                specificity=0.8,
                brier=0.16,
                nominal_calls=100,
            ),
            fit.NUM: dict(
                captured_fn=7, gap=0.14, worst=0.6, auroc=0.79, sensitivity=0.67, specificity=0.82
            ),
            fit.KNN: dict(captured_fn=9),
            fit.FUS: dict(captured_fn=10, gap=0.11, worst=0.58, brier=0.15),
            fit.SEL: dict(captured_fn=9, nominal_calls=60),
        },
        orient="index",
    )
    out = release.hypotheses(df)
    assert all(row["passed"] for row in out.values()) and out["H4"]["selective_candidate"]
    df.at[fit.MAIN, "captured_fn"] = 8
    df.at[fit.MAIN, "worst"] = 0.55
    assert not any(r["passed"] for r in release.hypotheses(df).values())


def test_release_rejects_extra_files_and_preserves_previous(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "PROJECT", tmp_path)
    monkeypatch.setattr(release, "PUBLIC", tmp_path / "phase11")
    monkeypatch.setattr(release, "WORK", tmp_path / ".runtime" / "phase11")
    public = release.PUBLIC / "local"
    for name in release.allowlist("local"):
        path = public / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("previous")
    extra = public / "unexpected.csv"
    extra.write_text("do not distribute")
    with pytest.raises(ValueError, match="Unexpected release layout"):
        release.publish("local")
    assert extra.read_text() == "do not distribute"
    extra.rename(tmp_path / "saved_fixture.csv")

    def fail(mode, dest):
        dest.mkdir()
        (dest / "report.md").write_text("partial")
        raise ValueError("late failure")

    monkeypatch.setattr(release, "render_release", fail)
    with pytest.raises(ValueError, match="late failure"):
        release.publish("local")
    assert (public / "report.md").read_text() == "previous"


def synthetic_sources(tmp_path, monkeypatch):
    project = tmp_path / "synthetic"
    work = project / ".runtime" / "phase11"
    inputs = project / "fake_inputs"
    files = inputs / "Files_files"
    files.mkdir(parents=True)
    work.mkdir(parents=True)
    for mod in (data, arch, bench, collect, fit, dec, ev, metrics, inj, sampling, release):
        monkeypatch.setattr(mod, "WORK", work)
    monkeypatch.setattr(release, "PUBLIC", project / "phase11")
    monkeypatch.setattr(release, "PROJECT", project)
    monkeypatch.setattr(collect, "FILES", files)
    monkeypatch.setattr(arch, "FILES", files)
    monkeypatch.setattr(arch, "DDI_ROOT", inputs)
    ledgerpath = work.parent / "synthetic.sqlite"
    for mod in (arch, tr):
        monkeypatch.setattr(mod, "LEDGER", ledgerpath)

    def never(*args, **kwargs):
        raise AssertionError("Network/client calls are forbidden in this fixture")

    monkeypatch.setattr(tr.client, "settings", never)
    monkeypatch.setattr(tr.client, "chat_completion", never)
    rng = np.random.default_rng(1401)
    n = 651
    ids = np.arange(1, n + 1, dtype=np.int64)
    y = (ids % 4 == 0).astype(int)
    df = pd.DataFrame(
        dict(
            DDI_ID=ids,
            skin_str=np.resize(["12", "34", "56"], n),
            y=y,
            split=np.where(ids <= 90, "test", "train"),
            is_cal45=(ids > 90) & (ids <= 135),
            malignant=y.astype(bool),
            DDI_file=[f"synthetic_{i}.png" for i in ids],
        )
    )
    df.to_csv(inputs / "ddi_metadata.csv", index=False)
    rawhash = digest((inputs / "ddi_metadata.csv").read_bytes())
    for mod in (arch, metrics, release):
        monkeypatch.setattr(mod, "METADATA_SHA", rawhash)
    for mod in (metrics, ev):
        monkeypatch.setattr(mod, "load_clean_split", lambda: df.copy())
    hashes = {}
    for r in df.itertuples():
        path = files / r.DDI_file
        Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(path)
        hashes[str(r.DDI_ID)] = digest(path.read_bytes())
    a = dict(ddi_ids=ids, ita=rng.normal(size=n), ita_group=np.resize(["12", "34", "56"], n))
    for k in fit.FEATURES:
        a[k] = rng.normal(size=(n, 5))
    np.savez_compressed(work / "features.npz", **a)
    save_json(work / "features.json", dict(images=hashes, sha=digest((work / "features.npz").read_bytes())))
    return work, df, a, rng


def test_full_synthetic_rehearsal(tmp_path, monkeypatch):
    # Never use production paths, real responses, or any original images.
    script = data.PROJECT / "scripts" / "plot_miccai_figures.py"
    work, df, a, rng = synthetic_sources(tmp_path, monkeypatch)
    collect.encoded.cache_clear()
    plan = collect.manifest(df, a)
    selection = sampling.freeze()
    assert selection["n"] == 250
    ledger = tr.Ledger()
    assert ledger.path.is_relative_to(tmp_path)
    ticks = 0

    def fixture_receipt(db, stage, key, value):
        nonlocal ticks
        ticks += 1
        start = 10.0 * ticks
        db.execute(
            """INSERT INTO attempts(stage,key,started,ended,wait_until,status,model,result,total_tokens)
                      VALUES(?,?,?,?,?,'ok','SYNTHETIC_TEST',?,1)""",
            (stage, key, start, start + 0.1, start + 7.5, canonical(value)),
        )

    snapshots = []
    with closing(ledger.db()) as db, db:
        for split in data.design(df):
            name, _, _, _, e, _ = split
            lib = plan[name]
            vis, stamp = fit.fit_vision(df, a, split)
            signals = rng.normal(size=(len(df), 3))
            signals[:, 0] = signals[:, 1:].mean(1)
            snap = bench.freeze_rows(df, a, split, lib, vis, stamp, signals)
            root = work / "full" / name
            save_json(root / "automatic.json", snap)
            save_json(root / "coverage.json", dict(status="complete", run_id=snap["run_id"]))
            cache = {}
            for i in e:
                did = int(a["ddi_ids"][i])
                keys = []
                for j in (0, 1):
                    key = f"test-{name}-{did}-{j}"
                    keys.append(key)
                    v = float(signals[i, 1 + j]) * (1 - 2 * j)
                    fixture_receipt(db, "p0", key, dict(a=min(v, 0.0), b=min(-v, 0.0)))
                cache[str(did)] = dict(keys=keys, s=float(signals[i, 0]), top_k=20)
            save_json(work / name / "signals.json", cache)
            snapshots.append(snap)
    for snap in snapshots:
        name = snap["lock"]["fold"]
        lib = plan[name]
        # The source compiler alone must suffice, without preparing a prior A trajectory.
        arch.compile_archive(snap, lib, "full", ledger)
        arc = arch.Archive("full", name)
        assert arc.verify_knowledge()
        first = arc.band["ids"][0]
        assert arc.view(first) and arc.view(first, original=True)
        assert arc.references(first, recalculate=True) == arc.references(first)

        def judge(msg):
            key = ledger.request_key("judge", msg, tr.parameters("judge"))
            decision = dict(action="continue", reason="boundary")
            if ledger.cached(key) is None:
                with closing(ledger.db()) as db, db:
                    fixture_receipt(db, "judge", key, decision)
            return tr.offline_judge(msg)

        dec.experiment(snap, lib, "full", judge=judge)
    collect.encoded.cache_clear()
    spec = util.spec_from_file_location("skinguard_test_figure", script)
    plot = util.module_from_spec(spec)
    spec.loader.exec_module(plot)
    for held in (False, True):
        dest = metrics.export("full", held=held)
        plot.figure(dest)
        summary = ev.report("full", held=held, judge=True)
        assert summary["B"]["coverage"] == 1.0 and summary["B"]["llm"]["early"] == 0
        assert not summary["B"]["gate"]["candidate"]
    pilot_dir = metrics.export("full", pilot=True, b=50)
    assert pilot_dir.name == "pilot_metrics"
    assert read_json(pilot_dir / "manifest.json")["scope"] == "pilot_cv1"
    pilot = ev.report("full", judge=True, pilot=True)
    assert pilot["confirmatory"] is False
    check = posthoc(ev.collect_pairs("full", ["cv1"], True)[0])
    assert check["post_hoc"] and check["n"] == pilot["B"]["complete_pairs"]
    assert check["conflict_rule_same_path"] == check["n"] - check["initial_conflict"]
    assert check["early_exit_wrong"] == check["early_exit_in_K"] == 0
    assert [v["fold"] for v in pilot["versions"]] == ["cv1"]
    for section in [pilot, *pilot["skin"].values()]:
        assert section["B"]["gate"]["candidate"] is None
        assert not section["B"]["gate"]["descriptive_criteria_met"]
    with pytest.raises(ValueError):
        metrics.export("full", held=True, pilot=True)
    with pytest.raises(ValueError):
        ev.report("local", pilot=True)
    with pytest.raises(ValueError, match="Unregistered pilot"):
        inj.controlled(pilot=True)
    audit = inj.controlled()
    assert audit["passed"] and audit["restored"] == 100 and audit["normal_fp"] == 0
    # XML is an isolated parser fixture, never an acceptance receipt for a real run.
    (work / "pytest_stage2.xml").write_text(
        '<testsuites><testsuite tests="1" failures="0" skipped="0" errors="0"/></testsuites>'
    )
    receipt = release.publish("full")
    assert receipt["mode"] == "full" and receipt["transport"]["served"] == ["SYNTHETIC_TEST"]
    report = release.PUBLIC / "full" / "report.md"
    sealed = digest(report.read_bytes())
    metrics_file = work / "full" / "cv_metrics" / "paired_decision.json"
    changed = read_json(metrics_file)
    changed["A"]["persistent"] += 1
    save_json(metrics_file, changed)
    with pytest.raises(ValueError, match="Decision files"):
        release.publish("full")
    assert digest(report.read_bytes()) == sealed
