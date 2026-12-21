"""Plan and collect strict out-of-fold image evidence, with no target label in requests."""

import argparse
from contextlib import closing
from functools import lru_cache

import numpy as np

from .phase11_data import (
    CROP_BOX,
    FILES,
    WORK,
    combined_norm_vecs,
    design,
    load_inputs,
    read_json,
    save_json,
)
from .phase11_transport import Ledger, Paused
from .vlm_audit import _PROMPT_PASS1, _PROMPT_PASS2, _caserag_messages, preprocess_image


def reference_rows(sim, y, train, i, ids):
    if i in train:
        raise ValueError("Target present in library")
    return ranked_pairs(sim[i], y, train, ids)


def ranked_pairs(sim_row, y, train, ids):
    by_class = []
    for label in [1, 0]:
        eligible = train[y[train] == label]
        if len(eligible) < 6:
            raise ValueError("Insufficient reference cases")
        by_class.append(eligible[np.lexsort((ids[eligible], -sim_row[eligible]))[:6]])
    return np.asarray(by_class).T.ravel()


def library_parts(f, c, d, e, inner):
    for j, (u, v) in enumerate(inner):
        if np.intersect1d(u, v).size or not np.array_equal(np.sort(np.r_[u, v]), f):
            raise ValueError("Invalid inner split")
        yield "v" + str(j), u, v
    yield "cal", f, c
    yield "dev", f, d
    yield "outer", f, e


def plan(df, a):
    ids = a["ddi_ids"]
    y = df.y.to_numpy()
    vec = combined_norm_vecs(a, np.arange(len(df)))
    sim = vec @ vec.T
    all_plans = {}
    for fold, f, c, d, e, inner in design(df):
        rows, parts = {}, {}
        for name, library, queries in library_parts(f, c, d, e, inner):
            parts[name] = dict(library=ids[library].tolist(), targets=ids[queries].tolist())
            for i in queries:
                idx = reference_rows(sim, y, library, i, ids)
                rows[str(ids[i])] = dict(
                    part=name,
                    refs=ids[idx].tolist(),
                    similarities=sim[i, idx].tolist(),
                    rank4=ids[library[np.lexsort((ids[library], -sim[i, library]))[:4]]].tolist(),
                )
        if len(rows) != len(df):
            raise ValueError("Missing row")
        all_plans[fold] = dict(parts=parts, rows=rows)
    return all_plans


@lru_cache(maxsize=1350)
def encoded(name, target):
    return preprocess_image(
        FILES / name,
        crop=CROP_BOX if target else None,
        max_side=512 if target else 384,
        jpeg_quality=95 if target else 90,
    )


def payload(target, row, allowed, meta):
    refs, sims = row["refs"], row["similarities"]
    if not (
        len(set(refs)) == len(refs) == len(sims) == 12
        and target not in allowed
        and set(refs).issubset(allowed)
        and np.isfinite(sims).all()
    ):
        raise ValueError("Invalid library reference")
    image, _ = encoded(meta[target].DDI_file, True)
    evidence = []
    for k, (did, similarity) in enumerate(zip(refs[:4], sims[:4])):
        m = meta[did]
        if m.y != 1 - k % 2:
            raise ValueError("Reference label drift")
        b64, _ = encoded(m.DDI_file, False)
        evidence.append(
            dict(
                b64=b64, cosine_sim=similarity, malignant=bool(m.y), disease=m.disease, skin_tone=m.skin_str
            )
        )
    return [_caserag_messages(image, evidence, p, True) for p in (_PROMPT_PASS1, _PROMPT_PASS2)]


def manifest(df, a):
    lib = plan(df, a)
    fp = dict(features=read_json(WORK / "features.json")["sha"], folds=lib)
    name = WORK / "study.json"
    if name.exists() and read_json(name) != fp:
        raise ValueError("Protocol drift")
    if not name.exists():
        save_json(name, fp)
    return lib


def collect(live=False, pairs=None, top_k=20, fold_only=None):
    from filelock import FileLock

    with FileLock(str(WORK / "collection.lock"), timeout=0), closing(Ledger()) as gateway:
        df, a = load_inputs()
        designs = manifest(df, a)
        meta = {int(r.DDI_ID): r for r in df.itertuples()}
        print("Verified input and folds. Attempts:", gateway.stats(), flush=True)
        completed, missing, fresh = 0, 0, 0
        for fold, data in designs.items():
            if fold_only and fold != fold_only:
                continue
            out = WORK / fold / "signals.json"
            failures_path = out.with_name("unavailable.json")
            failures = read_json(failures_path) if failures_path.is_file() else {}
            rows = {}
            if out.exists():
                rows = read_json(out)
            for key, row in data["rows"].items():
                allowed = set(data["parts"][row["part"]]["library"])
                messages = payload(int(key), row, allowed, meta)
                keys, values = [], []
                for direction, msg in zip(("forward", "swap"), messages):
                    try:
                        sha, res, cached = gateway.call("p0", msg, live=live, top_k=top_k)
                    except Paused:
                        save_json(out, rows)
                        print("Paused", fold, "completed pairs", completed, gateway.stats(), flush=True)
                        raise
                    keys.append(sha)
                    if res is None and cached:
                        failures.setdefault(key, {})[direction] = dict(request=sha, status="quarantined")
                        save_json(failures_path, failures)
                    if res is not None:
                        values.append(res["a"] - res["b"])
                        fresh += int(not cached)
                if len(values) != 2:
                    missing += 1
                    continue
                forward, swap = float(values[0]), float(-values[1])
                record = dict(keys=keys, forward=forward, swap=swap, s=(forward + swap) / 2, top_k=top_k)
                if key in rows and rows[key] != record:
                    raise Paused("Response or protocol changed")
                rows[key] = record
                completed += 1
                if completed % 10 == 0:
                    save_json(out, rows)
                if completed % 25 == 0:
                    print(f"{fold} {completed} pairs, {fresh} fresh, {missing} missing", flush=True)
                if pairs and completed >= pairs:
                    save_json(out, rows)
                    print("Preflight", completed, "pairs", gateway.stats(), flush=True)
                    return
            save_json(out, rows)
            print(f"{fold} stored={len(rows)}", gateway.stats(), flush=True)
        print("Finished", completed, "missing", missing, "new calls", fresh)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--live", action="store_true")
    cli.add_argument("--pairs", type=int)
    cli.add_argument("--fold", choices=["cv1", "cv2", "cv3", "cv4", "cv5", "test90"])
    cli.add_argument("--top-k", type=int, choices=(5, 20), default=20)
    cli.add_argument("--review-unknown", type=int)
    cli.add_argument("--review-pending", type=int)
    cli.add_argument("--review-connect", type=int)
    cli.add_argument("--review-rate", type=int)
    cli.add_argument("--quarantine", type=int)
    args = cli.parse_args()
    try:
        if args.review_rate is not None:
            Ledger().review_rate(args.review_rate)
        if args.review_connect is not None:
            Ledger().review_connect(args.review_connect)
        if args.review_pending is not None:
            Ledger().review_pending(args.review_pending)
            raise SystemExit("Interrupted request counted. Review separately after the cooldown.")
        if args.quarantine is not None:
            Ledger().quarantine(args.quarantine)
        if args.review_unknown is not None:
            Ledger().review_unknown(args.review_unknown)
        collect(args.live, args.pairs, args.top_k, args.fold)
    except Paused as exc:
        raise SystemExit(str(exc))
