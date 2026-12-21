"""Sealed-path evaluation. Labels and the fixed-arm future are never judge inputs."""

from collections import Counter
from contextlib import closing

import numpy as np
import pandas as pd

from .phase11_benchmark import load_snapshots
from .phase11_data import (
    GROUPS,
    SEED,
    WORK,
    canonical,
    digest,
    load_clean_split,
    read_json,
    save_json,
)
from .phase11_decision import (
    JUDGE_PROMPT,
    ROUNDS,
    band,
    fingerprint,
    in_band,
    target_label,
)
from .phase11_metrics import CV, ratio
from .phase11_transport import Ledger


def load_arm(snap, root, letter, library, incomplete=False):
    suffix = ".incomplete" if incomplete else ""
    t = read_json(root / f"arm_{letter}{suffix}.json")
    rows = t.pop("records")
    signature = t.pop("signature")
    if (
        bool(t.get("incomplete_snapshot", False)) != incomplete
        or signature != fingerprint(t, rows)
        or t["run_id"] != snap["run_id"]
        or t["band"] != band(snap["rows"], snap["lock"]["k"])
        or t["round_limit"] != ROUNDS
        or t["evidence"] != digest(canonical(library["rows"]).encode())
        or t["corpus"] != digest((root / "knowledge" / "corpus.json").read_bytes())
        or (letter == "B" and t["judge_prompt"] != digest(JUDGE_PROMPT.encode()))
        or [r["id"] for r in rows] != t["band"]["ids"]
    ):
        raise ValueError("Invalid paired trace or snapshot")
    return t["band"], rows, signature


def confusion(y, p):
    y, p = np.asarray(y, bool), np.asarray(p, bool)
    if len(y) != len(p):
        raise ValueError("Unpaired predictions")
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    tn = int((~y & ~p).sum())
    return dict(
        n=len(y),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        early=tp + fp,
        base_rate=ratio(tp + fn, len(y)),
        precision=ratio(tp, tp + fp),
        recall=ratio(tp, tp + fn),
        f1=ratio(2 * tp, 2 * tp + fp + fn),
    )


def collect_pairs(mode, names, judge, incomplete=False):
    # Check the paired trajectories before joining truth.
    snapshots = load_snapshots(mode, names)
    libs = read_json(WORK / "study.json")["folds"]
    pairs, versions = [], []
    for s in snapshots:
        fold = s["lock"]["fold"]
        root = WORK / mode / fold
        b, A, sa = load_arm(s, root, "A", libs[fold])
        B, sb = [None] * len(A), None
        if judge:
            _, B, sb = load_arm(s, root, "B", libs[fold], incomplete)
        versions.append(
            dict(
                fold=fold,
                run=s["run_id"],
                arm_A=sa,
                arm_B=sb,
                gray=len(A),
                center=b["center"],
                width=b["width"],
            )
        )
        idx = {r["id"]: r for r in s["rows"]}
        for a, o in zip(A, B):
            if o and o["status"] != "unresolved":
                nh = min(len(a["hashes"]), len(o["hashes"]))
                ns = min(len(a["history"]), len(o["history"]))
                if (
                    a["id"] != o["id"]
                    or o["hashes"][:nh] != a["hashes"][:nh]
                    or o["history"][:ns] != a["history"][:ns]
                    or o["early"] != (o["status"] == "early")
                    or (
                        target_label(a) is not None
                        and (o["rounds"] > a["rounds"] or (not o["early"] and o["status"] != a["status"]))
                    )
                    or (o["early"] and o["rounds"] >= ROUNDS)
                ):
                    raise ValueError("Unpaired controller actions")
            pairs.append(dict(id=a["id"], fold=fold, a=a, b=o, band=b, row=idx[a["id"]], Y=target_label(a)))
    truth = load_clean_split().set_index("DDI_ID")
    for r in pairs:
        r.update(truth=bool(truth.at[r["id"], "y"]), skin=str(truth.at[r["id"], "skin_str"]))
    return pairs, snapshots, versions


def null_path(r):
    row, b = r["row"], r["band"]
    for t in range(1, ROUNDS + 1):
        arm = "Null" + str(t)
        if not in_band(row["prob"][arm], b):
            return t, row["positive"][arm], False
    return ROUNDS, row["positive"][arm], True


def follow_up(rows):
    """Path outcomes, including mistakes on automatic exit and paired pathology changes."""
    got = [q for q in rows if q["Y"] is not None]
    paths = [q["a"] for q in got]
    null = [null_path(q) for q in got]
    out = dict(
        gray=len(rows),
        known=len(got),
        persistent=sum(q["Y"] for q in got),
        unknown=len(rows) - len(got),
        rounds=sum(a["rounds"] for a in paths),
        null_rounds=sum(e[0] for e in null),
        null_persistent=sum(e[2] for e in null),
        local_ms=sum(sum(a["tool_ms"]) for a in paths),
    )
    for label in ("fixed", "null"):
        finals = [
            (
                q["truth"],
                q["a"]["history"][0]["positive"],
                q["a"]["history"][-1]["positive"] if label == "fixed" else n[1],
                q["Y"] if label == "fixed" else n[2],
                q["a"]["rounds"] if label == "fixed" else n[0],
            )
            for q, n in zip(got, null)
        ]
        exits = [q for q in finals if not q[3]]
        out[label] = dict(
            exits=len(exits),
            at_1=sum(n == 1 for _, _, _, _, n in exits),
            at_2=sum(n == 2 for _, _, _, _, n in exits),
            exit_errors=sum(y != z for y, _, z, _, _ in exits),
            exit_fn=sum(y and not z for y, _, z, _, _ in exits),
            initially_wrong=sum(y != p for y, p, _, _, _ in finals),
            finally_wrong=sum(y != z for y, _, z, _, _ in finals),
            corrected=sum(y != p and y == z for y, p, z, _, _ in finals),
            worsened=sum(y == p and y != z for y, p, z, _, _ in finals),
        )
    out["round_summary"] = []
    for t in range(1, ROUNDS + 1):
        eligible = [q for q in got if q["a"]["rounds"] >= t]
        moves = [q["a"]["history"][t]["p"] - q["a"]["history"][t - 1]["p"] for q in eligible]
        null_eligible = [q for q, n in zip(got, null) if n[0] >= t]
        null_moves = [
            q["row"]["prob"]["Null" + str(t)]
            - (q["a"]["history"][0]["p"] if t == 1 else q["row"]["prob"]["Null" + str(t - 1)])
            for q in null_eligible
        ]
        out["round_summary"].append(
            dict(
                t=t,
                n=len(moves),
                mean_abs_change=ratio(sum(map(abs, moves)), len(moves)),
                n_null=len(null_moves),
                mean_abs_null_change=ratio(sum(map(abs, null_moves)), len(null_moves)),
                max_null_change=max(map(abs, null_moves), default=None),
            )
        )
    return out


def early_at(r):
    o = r["b"]
    return o["rounds"] if o and o["early"] else None


def matched(rows, rng=None):
    """Select by the current margin, or at random, within each fold and decision time."""
    actions = {}
    deficit = 0
    folds = sorted({q["fold"] for q in rows})
    for fold in folds:
        batch = [q for q in rows if q["fold"] == fold]
        for t in range(ROUNDS):
            count = sum(early_at(q) == t for q in batch)
            eligible = [q for q in batch if q["id"] not in actions and t < len(q["a"]["hashes"])]
            if rng is None:
                eligible.sort(key=lambda q: (abs(q["a"]["history"][t]["p"] - q["band"]["center"]), q["id"]))
            else:
                rng.shuffle(eligible)
            deficit += max(0, count - len(eligible))
            actions.update({q["id"]: t for q in eligible[:count]})
    return [actions.get(q["id"]) for q in rows], deficit


def score_policy(rows, times, deficit=0):
    duration = sum(q["a"]["rounds"] for q in rows)
    saved = sum(q["a"]["rounds"] - t for q, t in zip(rows, times) if t is not None)
    if len(rows) != len(times) or any(
        t is not None and not 0 <= t < q["a"]["rounds"] for q, t in zip(rows, times)
    ):
        raise ValueError("Action after stopping")
    z = confusion([q["Y"] for q in rows], [t is not None for t in times])
    z.update(
        early_by_time=[times.count(i) for i in range(ROUNDS)],
        deficit=deficit,
        saved_rounds=saved,
        rounds_A=duration,
        rounds_used=duration - saved,
        saved_fraction=ratio(saved, duration),
        extra_rate=ratio(z["fp"], len(rows)),
        total_requests=z["early"] + z["fn"],
        referred_at_cap=z["fn"],
    )
    return z


def acceptance(llm, rule, complete):
    c = dict(
        complete=complete,
        matched=rule["deficit"] == 0,
        precision_80=(llm["precision"] or 0.0) >= 0.8,
        recall_50=(llm["recall"] or 0.0) >= 0.5,
        saved_20=(llm["saved_fraction"] or 0.0) >= 0.2,
        extra_max_10=llm["extra_rate"] is not None and llm["extra_rate"] <= 0.1,
        beats_rule=llm["tp"] >= rule["tp"] + 1,
    )
    return dict(criteria=c, candidate=all(c.values()))


def compare(rows, reps=200):
    valid = [q for q in rows if q["Y"] is not None and q["b"] and q["b"]["early"] is not None]
    times = list(map(early_at, valid))
    base = score_policy(valid, [None] * len(valid))
    llm = score_policy(valid, times)
    closest = score_policy(valid, *matched(valid))
    rng = np.random.default_rng(SEED)
    sims = [score_policy(valid, *matched(valid, rng)) for _ in range(reps)]
    metrics = {}
    for key in ("tp", "fp", "saved_rounds", "deficit"):
        a = [s[key] for s in sims]
        metrics[key] = dict(mean=float(np.mean(a)), quantiles=np.quantile(a, [0.025, 0.975]).tolist())
    matched_sims = [s for s in sims if not s["deficit"]]
    metrics.update(
        reps=reps,
        fully_matched=len(matched_sims),
        p_ge_llm_conditional=ratio(sum(s["tp"] >= llm["tp"] for s in matched_sims), len(matched_sims)),
    )
    by_time = []
    for t in range(ROUNDS):
        at_risk = [q for q in valid if t < len(q["b"]["actions"])]
        by_time.append(
            dict(t=t, **confusion([q["Y"] for q in at_risk], [early_at(q) == t for q in at_risk]))
        )
    exits = [q for q in valid if q["b"]["status"] == "exit"]
    observed = [q for q in rows if q["b"] is not None and q["b"]["early"] is not None]
    all_exits = [q for q in observed if q["b"]["status"] == "exit"]
    operational = dict(
        valid=len(observed),
        unresolved=len(rows) - len(observed),
        exits=len(all_exits),
        exit_errors=sum(q["truth"] != q["b"]["history"][-1]["positive"] for q in all_exits),
        exit_fn=sum(q["truth"] and not q["b"]["history"][-1]["positive"] for q in all_exits),
        cap=sum(q["b"]["status"] == "cap" for q in observed),
        early=sum(q["b"]["status"] == "early" for q in observed),
        attempted_steps=sum(q["b"].get("rounds", 0) for q in rows if q["b"]),
    )
    return dict(
        gray=len(rows),
        a_known=sum(q["Y"] is not None for q in rows),
        b_valid=sum(q["b"] is not None and q["b"]["early"] is not None for q in rows),
        operational=operational,
        all_observed_early=sum(early_at(q) is not None for q in rows),
        complete_pairs=len(valid),
        coverage=ratio(len(valid), len(rows)),
        never=base,
        always=score_policy(valid, [0] * len(valid)),
        llm=llm,
        by_time=by_time,
        closest=closest,
        random=metrics,
        exits=len(exits),
        exit_errors=sum(q["truth"] != q["b"]["history"][-1]["positive"] for q in exits),
        exit_fn=sum(q["truth"] and not q["b"]["history"][-1]["positive"] for q in exits),
        projected_replay_ms_prefetched=sum(sum(q["a"]["tool_ms"][q["b"]["rounds"] :]) for q in valid),
        gate=acceptance(llm, closest, len(valid) == len(rows) > 0),
    )


def paired_ci(rows, draws=2000):
    """Descriptive, conditional on the frozen cohort, band, model and observed paths."""
    r = [q for q in rows if q["Y"] is not None and q["b"] and q["b"]["early"] is not None]
    if not r:
        return {}
    rng = np.random.default_rng(SEED)
    indices = []
    for fold in sorted({q["fold"] for q in r}):
        ix = [i for i, q in enumerate(r) if q["fold"] == fold]
        indices.append(rng.choice(ix, (draws, len(ix))))
    ix = np.column_stack(indices)
    y = np.asarray([q["Y"] for q in r], bool)[ix]
    early = np.asarray([q["b"]["early"] for q in r], bool)[ix]
    dur = np.array([q["a"]["rounds"] for q in r])[ix].sum(1)
    saved = dur - np.array([q["b"]["rounds"] for q in r])[ix].sum(1)
    tp = (y & early).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vals = dict(
            precision=tp / early.sum(1),
            recall=tp / y.sum(1),
            extra=(early & ~y).mean(1),
            f1=2 * tp / (y.sum(1) + early.sum(1)),
            saved=saved / dur,
        )
    out = {}
    for name, v in vals.items():
        valid = v[np.isfinite(v)]
        out[name] = dict(
            draws=draws,
            valid=len(valid),
            ci95=np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
        )
    return out


def workload(snap, pairs, arm):
    rows = snap["rows"]
    k = snap["lock"]["k"]
    group = [r for r in pairs if r["fold"] == snap["lock"]["fold"]]
    p = {r["id"] for r in rows if not r["initial_negative"]}
    s = {r["id"] for r in rows if r["selected"][r["main"]]}
    w = {r["id"] for r in rows if r["ood_warning"] or r["conflict"] or r["unstable"]}
    x = {r["id"] for r in group if r[arm]["status"] == "unresolved"}
    requests = {r["id"] for r in group if r[arm]["status"] in ("early", "cap")}
    if len(s) > k or s & p or (x | requests) & p:
        raise ValueError("Unfair allocation")
    # Separate operational scenario: exceptional cases first, manual requests next, then by v1 rank.
    order = [r["id"] for r in sorted((r for r in rows if r["initial_negative"]), key=lambda r: r["rank"])]
    queue = sorted(order, key=lambda i: 0 if i in x else 1 if i in requests else 2)
    admitted = set(queue[:k])
    return dict(
        k=k,
        P=len(p),
        N=len(order),
        U0=0,
        S=len(s),
        W=len(w),
        X=len(x),
        X_P=len(x & p),
        X_S=len(x & s),
        X_net=len(x - (p | s)),
        P_S_X=len(p | s | x),
        requests=len(requests),
        request_S=len(requests & s),
        net_requests=len(requests - (p | s | x)),
        work_union=len(requests | p | s | x),
        shared_used=len(admitted),
        shared_exception_backlog=len(x - admitted),
        shared_request_backlog=len(requests - admitted),
        shared_displaced_S=len(s - admitted),
        shared_union_backlog=len((x | s | requests) - admitted),
        manual_completed=0,
        repeat_contacts=0,
    )


def cost(ledger, stage, keys=None):
    with closing(ledger.db()) as db:
        rows = [
            dict(r)
            for r in db.execute("SELECT * FROM attempts WHERE stage=? ORDER BY seq", (stage,))
            if keys is None or r["key"] in keys
        ]
    elapsed = [(r["ended"] - r["started"]) * 1000 for r in rows if r["ended"] is not None]
    tokens = {k: sum((r[k] or 0) for r in rows) for k in ("input_tokens", "output_tokens", "total_tokens")}
    return dict(
        physical_attempts=len(rows),
        unique_keys=len({r["key"] for r in rows}),
        status=dict(Counter(r["status"] for r in rows)),
        **tokens,
        missing_usage=sum(r["total_tokens"] is None for r in rows),
        latency_ms_p50_p95=np.quantile(elapsed, [0.5, 0.95]).tolist() if elapsed else None,
        transport_seconds=sum(elapsed) / 1000,
        money=None,
        span_seconds=rows[-1]["ended"] - rows[0]["started"] if rows and rows[-1]["ended"] else None,
    )


def report(mode, *, held=False, judge=False, incomplete=False, verify_only=False, pilot=False):
    if pilot and (held or mode != "full" or not judge):
        raise ValueError("The pilot requires paired multimodal cv1 traces")
    names = ["cv1"] if pilot else (["test90"] if held else CV)
    prefix = "pilot" if pilot else "holdout" if held else "cv"
    pairs, snaps, versions = collect_pairs(mode, names, judge, incomplete)
    summary = dict(
        mode=mode,
        versions=versions,
        A=follow_up(pairs),
        skin={},
        workload={},
        incomplete_snapshot=incomplete,
    )
    out = WORK / mode / (prefix + "_metrics")
    out.mkdir(exist_ok=True, parents=True)
    for label in GROUPS:
        sub = [q for q in pairs if q["skin"] == label]
        grade = dict(A=follow_up(sub))
        if judge:
            grade["B"] = compare(sub)
        summary["skin"][label] = grade
    for letter in "ab" if judge else "a":
        folds = {s["lock"]["fold"]: workload(s, pairs, letter) for s in snaps}
        totals = {k: sum(v[k] for v in folds.values()) for k in next(iter(folds.values()))}
        summary["workload"][letter] = dict(folds=folds, total=totals)
    if judge:
        summary["B"] = compare(pairs)
        summary["B"]["ci"] = paired_ci(pairs)
        keys = [k for q in pairs for k in q["b"].get("request_keys", [])]
        summary["judge"] = dict(prefixes_considered=len(keys), **cost(Ledger(), "judge", set(keys)))
        if incomplete:
            summary["B"]["gate"]["candidate"] = False
        summary["B"]["saved_vlm_calls"] = 0
    if pilot:
        summary.update(scope="pilot_cv1", confirmatory=False)
        for section in [summary, *summary["skin"].values()]:
            gate = section["B"]["gate"]
            gate["descriptive_criteria_met"] = gate.pop("candidate")
            gate["candidate"] = None
    if verify_only:
        return summary
    label = "incomplete_" if incomplete else ""
    save_json(out / (label + ("paired_decision.json" if judge else "fixed_decision.json")), summary)
    records = []
    for q in pairs:
        b = q["b"] or {}
        a = q["a"]
        records.append(
            dict(
                id=q["id"],
                fold=q["fold"],
                skin=q["skin"],
                truth=q["truth"],
                A=a["status"],
                Y=q["Y"],
                A_rounds=a["rounds"],
                B=b.get("status"),
                early=b.get("early"),
                B_rounds=b.get("rounds"),
                initial=a["history"][0]["p"],
                last_observed_A=a["history"][-1]["p"],
                corrected_at_exit=a["status"] == "exit"
                and a["history"][0]["positive"] != q["truth"]
                and a["history"][-1]["positive"] == q["truth"],
            )
        )
    pd.DataFrame(records).to_csv(
        out / (label + ("decision_pairs.csv" if judge else "fixed_cases.csv")), index=False
    )
    print(mode, prefix, "fixed", summary["A"])
    if judge:
        print(
            "judge", summary["B"]["llm"], "matched", summary["B"]["closest"], "gate", summary["B"]["gate"]
        )
    return summary
