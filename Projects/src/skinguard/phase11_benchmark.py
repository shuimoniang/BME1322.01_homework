"""Freeze per-fold predictions and review lists before the evaluation-only join."""

import math

import numpy as np

from .phase11_collect import manifest
from .phase11_data import (
    WORK,
    canonical,
    design,
    digest,
    load_inputs,
    read_json,
    save_json,
)
from .phase11_fit import (
    LOCAL,
    MAIN,
    NUM,
    RAG,
    RAW,
    fit_vision,
    read_evidence,
    score_fold,
)


def queue(rows, arm, k):
    eligible = [
        r for r in rows if r["initial_negative"] and arm in r["score"] and math.isfinite(r["score"][arm])
    ]
    ranked = sorted(eligible, key=lambda r: (-r["score"][arm], r["id"]))
    return [r["id"] for r in ranked[:k]]


def freeze_rows(df, a, split, lib, vision, stamp, signals=None):
    name, f, c, d, e, inner = split
    scores, probs, lock, est, route = score_fold(df, a, split, vision, lib, signals)
    main = MAIN if signals is not None else LOCAL
    image_sha = read_json(WORK / "features.json")["images"]
    rows = []
    lock["vision"] = stamp
    lock["fit_library"] = digest(canonical(lib["parts"]).encode())
    lock["fit_evidence"] = digest(
        canonical([lib["rows"][str(a["ddi_ids"][i])] for i in np.r_[f, c, d]]).encode()
    )
    if signals is not None:
        lock["training_signal_digest"] = digest(signals[np.r_[f, c, d]].tobytes())
    for i in e:
        did = int(a["ddi_ids"][i])
        refs = lib["rows"][str(did)]
        if refs["part"] != "outer" or not set(refs["refs"]) <= set(lock["fit_indices"]):
            raise ValueError("Foreign reference")
        score = {arm: float(values[i]) for arm, values in scores.items()}
        prob = {arm: float(values[i]) for arm, values in probs.items()}
        positive = {arm: s >= lock["op"][arm]["threshold"] for arm, s in score.items()}
        row = dict(
            id=did,
            fold=name,
            version=1,
            main=main,
            initial_negative=not positive[RAW],
            score=score,
            prob=prob,
            positive=positive,
            est=str(est[i]),
            ita=str(a["ita_group"][i]),
            p_dark=float(vision["tones"][i, 2]),
            routed=bool(route[i]),
            image_sha=image_sha[str(did)],
            refs=refs["refs"][:4],
            sim=refs["similarities"][:4],
            ood_warning=max(refs["similarities"][:2]) < lock["similarity05"],
            conflict=None,
            drift=None,
            unstable=None,
        )
        if signals is not None:
            row.update(
                ab=signals[i, 1:].tolist(),
                drift=float(abs(signals[i, 1] - signals[i, 2])),
                conflict=positive[NUM] != positive[RAG],
            )
            row["unstable"] = row["drift"] > lock["drift95"]
        rows.append(row)
    n = sum(r["initial_negative"] for r in rows)
    k = (n + 4) // 5 if name == "test90" else n // 5
    selected = {arm: queue(rows, arm, k) for arm in scores}
    ranked = queue(rows, main, n)
    for r in rows:
        r["selected"] = {arm: r["id"] in ids for arm, ids in selected.items()}
        r["rank"] = ranked.index(r["id"]) + 1 if r["initial_negative"] else None
    lock.update(k=k, n_neg=n, main=main)
    run_id = digest(canonical([lock, rows]).encode())
    return dict(run_id=run_id, lock=lock, rows=rows)


def verify_snapshot(snapshot):
    if snapshot["run_id"] != digest(canonical([snapshot["lock"], snapshot["rows"]]).encode()):
        raise ValueError("Frozen prediction drift")
    return snapshot


def incomplete_rows(df, a, split, lib, vision, signals, observed):
    """Preserve every evaluation target and the original K, never impute missing model evidence."""
    name, f, c, d, e, _ = split
    fit_ready = bool(observed[np.r_[f, c, d]].all())
    scores, probs, lock, est, route = score_fold(df, a, split, vision, lib, signals if fit_ready else None)
    rows = []
    for i in e:
        did = int(a["ddi_ids"][i])
        raw = float(scores[RAW][i])
        valid = fit_ready and bool(observed[i])
        score = float(scores[MAIN][i]) if valid else None
        row = dict(
            id=did,
            fold=name,
            initial_negative=bool(raw < lock["op"][RAW]["threshold"]),
            status="unavailable_fit" if not fit_ready else "valid" if valid else "missing_evidence",
            automatic_score=score,
            probability=float(probs[MAIN][i]) if valid else None,
            positive=bool(score >= lock["op"][MAIN]["threshold"]) if valid else None,
            acquired=bool(observed[i]),
            selected=False,
        )
        rows.append(row)
    n = sum(r["initial_negative"] for r in rows)
    k = (n + 4) // 5 if name == "test90" else n // 5
    available = sorted(
        [r for r in rows if r["initial_negative"] and r["status"] == "valid"],
        key=lambda r: (-r["automatic_score"], r["id"]),
    )
    for r in available[:k]:
        r["selected"] = True
    result = dict(
        fold=name,
        rows=rows,
        k=k,
        n_neg=n,
        filled=min(k, len(available)),
        missing=len(e) - sum(r["status"] == "valid" for r in rows),
        fit_ready=fit_ready,
        threshold=lock["op"][MAIN]["threshold"] if fit_ready else None,
        initial_threshold=lock["op"][RAW]["threshold"],
        scope="incomplete_diagnostics_only",
    )
    return dict(payload=result, run_id=digest(canonical(result).encode()))


def run(mode="local", only=None):
    if mode not in ("local", "full"):
        raise ValueError("Invalid model scope")
    df, a = load_inputs()
    plans = manifest(df, a)
    target = WORK / mode
    status = {}
    for split in design(df):
        name, f, c, d, e, inner = split
        if only and name not in only:
            continue
        lib = plans[name]
        vis, stamp = fit_vision(df, a, split)
        signals = None
        if mode == "full":
            signals = read_evidence(df, lib, name, allow_partial=True)
            observed = np.isfinite(signals).all(axis=1)
            counts = {
                label: dict(
                    expected=len(idx),
                    valid=int(observed[idx].sum()),
                    missing_ids=a["ddi_ids"][idx[~observed[idx]]].tolist(),
                )
                for label, idx in zip("FCDE", [f, c, d, e])
            }
            if not observed.all():
                partial = incomplete_rows(df, a, split, lib, vis, signals, observed)
                status[name] = dict(status="incomplete", counts=counts, run_id=partial["run_id"])
                save_json(target / name / "incomplete_diagnostics.json", partial)
                save_json(target / name / "coverage.json", status[name])
                print(name, "incomplete", int(observed.sum()), "/", len(df))
                continue
        snap = freeze_rows(df, a, split, lib, vis, stamp, signals)
        p = target / name / "automatic.json"
        if p.exists() and read_json(p) != snap:
            raise ValueError(f"{name} frozen output changed; do not overwrite")
        save_json(p, snap)
        status[name] = dict(status="complete", n=len(e), run_id=snap["run_id"])
        if mode == "full":
            status[name]["counts"] = counts
        save_json(target / name / "coverage.json", status[name])
        print(name, mode, "sealed", len(e), "N", snap["lock"]["n_neg"], "K", snap["lock"]["k"])
    return status


def load_snapshots(mode, names):
    snaps = []
    for name in names:
        folder = WORK / mode / name
        meta = read_json(folder / "coverage.json")
        if meta["status"] != "complete":
            raise ValueError(f"{name} incomplete")
        s = verify_snapshot(read_json(folder / "automatic.json"))
        if (
            s["run_id"] != meta["run_id"]
            or s["lock"]["fold"] != name
            or s["lock"]["main"] != (MAIN if mode == "full" else LOCAL)
        ):
            raise ValueError("Wrong run or model scope")
        snaps.append(s)
    return snaps
