"""Only this reporting layer joins hold-out labels to sealed decisions."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score

from .phase11_benchmark import load_snapshots
from .phase11_data import (
    GROUPS,
    METADATA_SHA,
    SEED,
    WORK,
    digest,
    load_clean_split,
    save_json,
)
from .phase11_fit import FUS, KNN, LOCAL, MAIN, NUM, RAG, RAW, SEL, SOFT

CV = ["cv" + str(i) for i in range(1, 6)]


def revealed(snapshots):
    truth = load_clean_split().set_index("DDI_ID")
    rows = []
    for snap in snapshots:
        lock = snap["lock"]
        for r in snap["rows"]:
            did = r["id"]
            row = dict(
                DDI_ID=did,
                fold=r["fold"],
                run_id=snap["run_id"],
                main=r["main"],
                initial_negative=r["initial_negative"],
                y=int(truth.at[did, "y"]),
                skin=str(truth.at[did, "skin_str"]),
                est=r["est"],
                auto_ita=r["ita"],
                rank=r["rank"],
                routed=r["routed"],
                ood_warning=r["ood_warning"],
                conflict=r["conflict"],
                unstable=r["unstable"],
            )
            for arm in r["score"]:
                row.update(
                    {f"{col}_{arm}": r[col][arm] for col in ("score", "prob", "positive", "selected")}
                )
                row["threshold_" + arm] = lock["op"][arm]["threshold"]
            rows.append(row)
    table = pd.DataFrame(rows)
    if table.DDI_ID.duplicated().any():
        raise ValueError("Duplicate evaluation target")
    return table


def ratio(a, b):
    return float(a / b) if b else None


def counts(y, p):
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    tn = int((~y & ~p).sum())
    f1p = ratio(2 * tp, 2 * tp + fp + fn)
    f1n = ratio(2 * tn, 2 * tn + fp + fn)
    return dict(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        sensitivity=ratio(tp, tp + fn),
        specificity=ratio(tn, tn + fp),
        accuracy=ratio(tp + tn, len(y)),
        macro_f1=(f1p + f1n) / 2 if None not in (f1p, f1n) else None,
    )


def classify(df, arm):
    y = df.y.to_numpy(bool)
    p = df["positive_" + arm].to_numpy(bool)
    prob = df["prob_" + arm].to_numpy()
    neg = df.initial_negative.to_numpy(bool)
    s = df["selected_" + arm].to_numpy(bool)
    hit = int((s & y).sum())
    missed = int((neg & y).sum())
    if np.any(s & ~neg):
        raise ValueError("Non-eligible case in queue")
    auroc = ap = 0.0
    valid = True
    for _, g in df.groupby("fold"):
        if g.y.nunique() != 2:
            valid = False
            break
        auroc += len(g) * roc_auc_score(g.y, g["score_" + arm])
        ap += len(g) * average_precision_score(g.y, g["score_" + arm])
    bins = np.minimum(9, (prob * 10).astype(int))
    ece = sum(abs((prob[bins == j] - y[bins == j]).sum()) for j in range(10))
    return dict(
        arm=arm,
        n=len(df),
        malignant=int(y.sum()),
        **counts(y, p),
        auroc=ratio(auroc, len(y)) if valid else None,
        ap=ratio(ap, len(y)) if valid else None,
        brier=ratio(((prob - y) ** 2).sum(), len(y)),
        ece=ratio(ece, len(y)),
        initial_negative=int(neg.sum()),
        initial_fn=missed,
        k=int(s.sum()),
        captured_fn=hit,
        residual_fn=missed - hit,
        fn_capture=ratio(hit, missed),
        precision_at_k=ratio(hit, s.sum()),
    )


def picked(df, arm, pooled=False):
    ids = df.DDI_ID.to_numpy()
    if not pooled:
        return set(ids[df["selected_" + arm]])
    sub = df[df.initial_negative]
    return set(
        sub.sort_values(["score_" + arm, "DDI_ID"], ascending=[False, True]).DDI_ID.iloc[
            : (len(sub) + 4) // 5
        ]
    )


def pair_table(df, main, arms):
    truth = set(df.loc[df.y == 1, "DDI_ID"])
    rows = []
    for pooled in [False, True] if df.fold.nunique() > 1 else [False]:
        focus = picked(df, main, pooled)
        a = focus & truth
        for arm in arms:
            other = picked(df, arm, pooled)
            if len(focus) != len(other):
                raise ValueError("K varies by arm")
            b = other & truth
            rows.append(
                dict(
                    main=main,
                    comparison=arm,
                    scope="pooled_exploratory" if pooled else "locked",
                    k=len(focus),
                    main_hits=len(a),
                    other_hits=len(b),
                    common=len(a & b),
                    gained=len(a - b),
                    lost=len(b - a),
                    net=len(a) - len(b),
                    gained_ids=sorted(map(int, a - b)),
                    lost_ids=sorted(map(int, b - a)),
                )
            )
    return rows


def random_route(df, reps=200):
    rng = np.random.default_rng(SEED)
    hit = np.zeros(reps, int)
    for _, g in df.groupby("fold"):
        route_count = int(g.routed.sum())
        y = g.y.to_numpy()
        ix = np.flatnonzero(g.initial_negative)
        k = int(g["selected_" + MAIN].sum())
        ids = g.DDI_ID.to_numpy()
        fused = g["score_" + MAIN].to_numpy()
        vis = g["score_" + LOCAL].to_numpy()
        for i in range(reps):
            scores = vis.copy()
            use = rng.choice(len(g), route_count, replace=False)
            scores[use] = fused[use]
            order = np.lexsort((ids[ix], -scores[ix]))
            hit[i] += int(y[ix[order[:k]]].sum())
    return dict(
        reps=reps,
        nominal_calls=2 * int(df.routed.sum()),
        mean=float(hit.mean()),
        hits_95=np.quantile(hit, [0.025, 0.975]).tolist(),
        hits=hit.tolist(),
    )


def bootstrap(df, main, comparisons, b=2000):
    """Paired, within-fold resamples. Recompute both K and ordering in each resample."""
    rng = np.random.default_rng(SEED)
    arms = [main] + comparisons
    shape = (len(arms), b)
    hit = np.zeros(shape)
    auc = np.zeros(shape)
    ap = np.zeros(shape)
    denom = np.zeros(b)
    tp = np.zeros((len(arms), b, 3))
    positives = np.zeros((b, 3))
    for fold, g in df.groupby("fold"):
        is_cv = fold != "test90"
        n = len(g)
        sample = rng.integers(n, size=(b, n))
        idx = np.take(g.DDI_ID.to_numpy(), sample)
        neg = np.take(g.initial_negative.to_numpy(bool), sample)
        y = np.take(g.y.to_numpy(), sample)
        m = np.sum(y, axis=1)
        k = (neg.sum(1) + (0 if is_cv else 4)) // 5
        denom += (neg * y).sum(1)
        group = np.take(g.skin.to_numpy(str), sample)
        for j, t in enumerate(GROUPS):
            positives[:, j] += ((group == t) * y).sum(1)
        for a, arm in enumerate(arms):
            sc = np.take(g["score_" + arm].to_numpy(), sample)
            pred = np.take(g["positive_" + arm].to_numpy(), sample)
            for j, t in enumerate(GROUPS):
                tp[a, :, j] += ((group == t) * y * pred).sum(1)
            order = np.lexsort((idx, np.where(neg, -sc, np.inf)), axis=1)
            hit[a] += ((np.arange(n)[None, :] < k[:, None]) * np.take_along_axis(y, order, axis=1)).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                ranks = rankdata(sc, axis=1)
                auc[a] += n * ((ranks * y).sum(1) - m * (m + 1) / 2) / (m * (n - m))
                order = np.argsort(-sc, axis=1)
                sorted_s = np.take_along_axis(sc, order, axis=1)
                cum = np.cumsum(np.take_along_axis(y, order, axis=1), axis=1)
                ends = np.column_stack((np.diff(sorted_s, axis=1) != 0, np.ones(b, bool)))
                endpos = np.minimum.accumulate(np.where(ends, np.arange(n), n)[:, ::-1], axis=1)[:, ::-1]
                precision = np.take_along_axis(cum / (np.arange(n) + 1), endpos, axis=1)
                ap[a] += n * (precision * np.take_along_axis(y, order, axis=1)).sum(1) / m

    def ci(x):
        valid = x[np.isfinite(x)]
        return dict(
            valid=len(valid), ci95=np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        sens = tp / positives
        gap = np.ptp(sens, axis=2)
        worst = np.min(sens, axis=2)
        metrics = dict(
            hits=hit, capture=hit / denom, auroc=auc / len(df), ap=ap / len(df), gap=gap, worst=worst
        )
    return {
        f"{main}-vs-{arm}": {k: ci(t[0] - t[i]) for k, t in metrics.items()}
        for i, arm in enumerate(arms[1:], 1)
    }


def export(mode, held=False, b=2000, *, pilot=False):
    if pilot and (held or mode != "full"):
        raise ValueError("The pilot is the first multimodal outer fold only")
    names = ["cv1"] if pilot else (["test90"] if held else CV)
    snapshots = load_snapshots(mode, names)
    df = revealed(snapshots)
    expected = 131 if pilot else (90 if held else 651)
    if len(df) != expected:
        raise ValueError("Incomplete cohort")
    out = WORK / mode / ("pilot_metrics" if pilot else "holdout_metrics" if held else "cv_metrics")
    out.mkdir(exist_ok=True, parents=True)
    arms = list(snapshots[0]["lock"]["op"])
    main = snapshots[0]["lock"]["main"]
    groups, summary, folds = [], [], []
    for arm in arms:
        for name, sub in df.groupby("fold"):
            folds.append(
                dict(fold=name, threshold=float(sub["threshold_" + arm].iloc[0]), **classify(sub, arm))
            )
        for by in ("skin", "est", "auto_ita"):
            for label, sub in df.groupby(by):
                groups.append(dict(strata=by, group=label, **classify(sub, arm)))
        sens = [r["sensitivity"] for r in groups if r["arm"] == arm and r["strata"] == "skin"]
        valid = len(sens) == 3 and None not in sens
        nominal = 0
        if mode == "full" and arm in [RAG, FUS, MAIN, SOFT, "Round1", "Round2", "Null1", "Null2"]:
            nominal = len(df) * 2
        elif arm == SEL:
            nominal = int(df.routed.sum()) * 2
        summary.append(
            dict(
                **classify(df, arm),
                worst=min(sens) if valid else None,
                gap=max(sens) - min(sens) if valid else None,
                nominal_calls=nominal,
            )
        )
    comparisons = [NUM, KNN, RAW] + ([FUS, SEL] if mode == "full" else [])
    save_json(out / "paired_uncertainty.json", bootstrap(df, main, comparisons, b))
    if mode == "full":
        save_json(out / "random_route.json", random_route(df))
    pairs = pair_table(df, main, arms)
    for label, tab in [("summary", summary), ("skin_groups", groups), ("folds", folds), ("paired", pairs)]:
        pd.DataFrame(tab).to_csv(out / (label + ".csv"), index=False)
    df.to_csv(out / "predictions.csv", index=False)
    df[df.DDI_ID.isin([13, 67])].to_csv(out / "examples.csv", index=False)
    pd.crosstab(df.skin, df.est).reindex(index=GROUPS, columns=GROUPS, fill_value=0).to_csv(
        out / "tone_confusion.csv"
    )
    files = [
        "summary.csv",
        "folds.csv",
        "predictions.csv",
        "paired.csv",
        "skin_groups.csv",
        "examples.csv",
        "tone_confusion.csv",
        "paired_uncertainty.json",
    ] + (["random_route.json"] if mode == "full" else [])
    hashes = {name: digest((out / name).read_bytes()) for name in files}
    save_json(
        out / "manifest.json",
        dict(
            mode=mode,
            **({"scope": "pilot_cv1"} if pilot else {}),
            main=main,
            metadata_sha=METADATA_SHA,
            files=hashes,
            runs=[s["run_id"] for s in snapshots],
            n=expected,
            b=b,
            initial_failed=0,
            initial_failed_malignant=0,
        ),
    )
    print(
        mode,
        names[0],
        "complete",
        [
            (t["arm"], t["captured_fn"], t["initial_fn"], t["k"])
            for t in summary
            if t["arm"] in [NUM, KNN, main, FUS, SEL]
        ],
    )
    return out


def incomplete_counts(name):
    """Join truth only to a sealed diagnostic copy. Never mix partial data with the primary report."""
    from .phase11_data import canonical, read_json

    folder = WORK / "full" / name
    coverage = read_json(folder / "coverage.json")
    diagnostic = read_json(folder / "incomplete_diagnostics.json")
    body = diagnostic["payload"]
    if (
        coverage["status"] != "incomplete"
        or coverage["run_id"] != digest(canonical(body).encode())
        or body["fold"] != name
        or body["scope"] != "incomplete_diagnostics_only"
    ):
        raise ValueError("Unsealed incomplete cohort")
    truth = load_clean_split().set_index("DDI_ID")
    rows = body["rows"]
    y = np.array([truth.at[r["id"], "y"] for r in rows], bool)
    usable = np.array([r["status"] == "valid" for r in rows])
    pred = np.array([bool(r["positive"]) for r in rows])
    selected = np.array([r["selected"] for r in rows])
    neg = np.array([r["initial_negative"] for r in rows])
    event = dict(
        scope=body["scope"],
        run_id=coverage["run_id"],
        total=len(y),
        coverage=int(usable.sum()),
        unavailable=int((~usable).sum()),
        unavailable_malignant=int((~usable & y).sum()),
        unavailable_benign=int((~usable & ~y).sum()),
        valid_only=counts(y[usable], pred[usable]),
        N=int(neg.sum()),
        initial_fn=int((neg & y).sum()),
        k=body["k"],
        filled=int(selected.sum()),
        selected_malignant=int((selected & y).sum()),
    )
    save_json(folder / "incomplete_counts.json", event)
    return event
