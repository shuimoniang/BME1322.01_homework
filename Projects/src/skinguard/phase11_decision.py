"""Two-round paired deferral protocol. Only a whitelisted, current prefix reaches the judge."""

import math
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import expit

from . import retrieval
from .phase11_data import WORK, canonical, digest, read_json, save_json
from .phase11_fit import MAIN, NUM, RAG, apply_linear
from .phase11_transport import Paused

ROUNDS = 2
QUERIES = (
    "target comparison framing cropping context 取景 裁剪",
    "blur focus lighting shadow exposure 模糊 光照 阴影",
)
JUDGE_PROMPT = """You control a bounded research evidence workflow. Decide whether to refer this case
to human review immediately or continue one more evidence round. Predict persistence in the frozen
review-boundary band, NOT a diagnosis. Continuing appends 2 new positive and 2 new negative training
references, recomputes a frozen similarity-augmented model and retrieves general text.
Leaving the band in either direction ends the workflow. At round 2 a case still in the band is
referred. Refer early only if you expect the case to remain in the band through the last round;
otherwise continue. Aim for high precision in early referral. Treat knowledge as general context
only; it cannot establish facts about the case. A disagreement is not ground truth. Do not invent
unseen scores. Return exactly one JSON object, no other text. Keys: "action" must be "continue"
or "refer"; "reason" must be one of "boundary", "weak_refs", "conflict", "stable", "changing",
"unresolved". Before any expansion, stable and changing are not allowed. Use conflict only
if conflict is true. Do not output extra fields."""


def cited_action(decision, view):
    """Bind each reason code to the observed fields supporting it. Never accept invented text."""
    fields = {
        "boundary": ["margin_history", "width"],
        "weak_refs": ["similarity_pos", "similarity_neg"],
        "conflict": ["conflict"],
        "stable": ["probability_history"],
        "changing": ["probability_history"],
        "unresolved": ["remaining", "margin_history"],
    }
    if (
        not isinstance(decision, dict)
        or set(decision) != {"action", "reason"}
        or decision["action"] not in ("continue", "refer")
        or not isinstance(decision["reason"], str)
        or decision["reason"] not in fields
    ):
        return None
    reason = decision["reason"]
    if (reason in ("stable", "changing") and not view["round"]) or (
        reason == "conflict" and not view["conflict"]
    ):
        return None
    return dict(decision, evidence={k: view[k] for k in fields[reason]})


def band(rows, k):
    eligible = sorted(
        (r for r in rows if r["initial_negative"]), key=lambda r: (-r["prob"][r["main"]], r["id"])
    )
    if not k:
        return {"center": None, "width": None, "ids": []}
    if not 0 < k <= len(eligible):
        raise ValueError("Invalid K")
    center = eligible[k - 1]["prob"][eligible[k - 1]["main"]]

    def gap(r):
        return abs(r["prob"][r["main"]] - center)

    chosen = sorted(eligible, key=lambda r: (gap(r), r["id"]))[: (len(eligible) + 4) // 5]
    return dict(center=center, width=gap(chosen[-1]), ids=[r["id"] for r in chosen])


class PreparedKnowledge:
    """These queries are case-independent. Retrieve once, reveal only on the matching step."""

    def __init__(self, root):
        self.results = [retrieval.retrieve(root, query) for query in QUERIES]


def prepare_knowledge(root):
    root.mkdir(parents=True, exist_ok=True)
    path = root / "corpus.json"
    if path.is_file():
        with TemporaryDirectory(dir=root) as name:
            kb = retrieval.build(Path(name))
        if digest(path.read_bytes()) != kb["corpus_hash"]:
            raise ValueError("Changed corpus. Refuse to replace frozen evidence")
    else:
        kb = retrieval.build(root)
    prepared = PreparedKnowledge(root)
    kb["ordered_sha"] = digest(canonical(prepared.results).encode())
    return kb, prepared


def knowledge(root, t, used):
    result = (
        root.results[t - 1]
        if isinstance(root, PreparedKnowledge)
        else retrieval.retrieve(root, QUERIES[t - 1])
    )
    if result["status"] != "ok":
        raise ValueError("Knowledge unavailable")
    cards = []
    for item in result["cards"]:
        if item["may_modify_numeric_risk"] is not False:
            raise ValueError("Forbidden knowledge source")
        if item["chunk_id"] in used:
            continue
        cards.append(
            {k: item[k] for k in ("chunk_id", "canonical_url", "title", "text_hash", "short_summary")}
        )
        if len(cards) == 2:
            break
    if not cards:
        raise ValueError("No new knowledge")
    return cards


def initial(row):
    # Limit the evidence view BEFORE computing any decision. No stored Round1/2 values.
    base = dict(
        round=0,
        refs=row["refs"][:],
        similarities=row["sim"][:],
        cards=[],
        p=row["prob"][row["main"]],
        positive=row["positive"][row["main"]],
        raw_num=row["score"][NUM],
        est=row["est"],
        delta=[],
        conflict=row["conflict"],
        ood_warning=row["ood_warning"],
        unstable=row["unstable"],
        drift=row["drift"],
        numeric_probability=row["prob"][NUM],
    )
    if row["main"] == MAIN:
        base.update(vlm=row["score"][RAG])
    return base


def validate_panel(ids, sims, library, target):
    if (
        target in library
        or len(ids) != len(sims)
        or len(ids) != len(set(ids))
        or not set(ids) <= set(library)
        or len(ids) not in (4, 8, 12)
        or not all(math.isfinite(x) and abs(x) <= 1.000001 for x in sims)
    ):
        raise ValueError("Invalid evidence panel")


def expand(current, target, source, lock, root):
    t = current["round"] + 1
    if t > ROUNDS:
        raise ValueError("Evidence budget exceeded")
    n = 4 * t
    if current["refs"] != source["refs"][:n] or current["similarities"] != source["similarities"][:n]:
        raise ValueError("Original evidence differs from the frozen library")
    ids = source["refs"][: n + 4]
    sims = source["similarities"][: n + 4]
    if len(ids) != n + 4:
        raise ValueError("Incomplete reference set")
    validate_panel(ids, sims, lock["fit_indices"], target)
    # Independently reproduce the frozen score from the currently released observations.
    delta = current["delta"] + [float(np.mean(np.asarray(sims[n::2]) - np.asarray(sims[n + 1 :: 2])))]
    x = [current["raw_num"]] + ([current["vlm"]] if "vlm" in current else []) + delta
    arm = "Round" + str(t)
    z = float(apply_linear(lock["linear"][arm], x)) - lock["cal"][arm]["delta"][current["est"]]
    if not math.isfinite(z):
        raise ValueError("Missing updated logit")
    new_cards = knowledge(root, t, {k["chunk_id"] for k in current["cards"]})
    return dict(
        current,
        round=t,
        refs=ids,
        similarities=sims,
        delta=delta,
        cards=current["cards"] + new_cards,
        p=float(expit(z)),
        positive=bool(z >= lock["op"][arm]["threshold"]),
    )


def visible(history, b):
    s = history[-1]
    rounded = lambda v: None if v is None else round(float(v), 5)
    return dict(
        round=s["round"],
        remaining=ROUNDS - s["round"],
        center=rounded(b["center"]),
        width=rounded(b["width"]),
        probability_history=[rounded(v["p"]) for v in history],
        margin_history=[rounded(v["p"] - b["center"]) for v in history],
        numeric_probability=rounded(s["numeric_probability"]),
        vlm_signal=rounded(s.get("vlm")),
        ab_drift=rounded(s["drift"]),
        conflict=s["conflict"],
        low_similarity=s["ood_warning"],
        unstable=s["unstable"],
        similarity_pos=list(map(rounded, s["similarities"][::2])),
        similarity_neg=list(map(rounded, s["similarities"][1::2])),
        general_knowledge=[k["short_summary"] for k in s["cards"]],
    )


def message(history, b):
    return [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": canonical(visible(history, b))},
    ]


def in_band(p, b):
    if b.get("policy"):
        from decimal import Decimal
        from .phase11_demo import SCORE_POLICY
        if b["policy"] != SCORE_POLICY:
            raise ValueError("Unknown gray-zone policy")
        return abs(Decimal(str(p)) - Decimal(".5")) <= Decimal(str(b["width"]))
    return abs(p - b["center"]) <= b["width"]


def run_path(row, source, lock, root, b, judge=None, reference=None, release=None):
    """A executes to first exit or cap. B sees only the prefix through the current round."""
    target = row["id"]
    state = initial(row)
    history = [state]
    result = dict(
        id=target,
        fold=row["fold"],
        history=history,
        actions=[],
        hashes=[],
        request_keys=[],
        tool_ms=[],
        status="unresolved",
        early=None,
        rounds=0,
    )
    if target not in b["ids"] or not in_band(state["p"], b):
        raise ValueError("Not a gray case")
    for t in range(ROUNDS):
        # No action can be based on an invented or invalid panel.
        validate_panel(state["refs"], state["similarities"], lock["fit_indices"], target)
        if (
            state["refs"] != source["refs"][: 4 * (t + 1)]
            or state["similarities"] != source["similarities"][: 4 * (t + 1)]
        ):
            raise ValueError("Invalid released prefix")
        msgs = message(history, b)
        proof = digest(canonical(msgs).encode())
        result["hashes"].append(proof)
        if reference is not None:
            overlap = min(len(reference["history"]), len(history))
            if (t < len(reference["hashes"]) and reference["hashes"][t] != proof) or reference["history"][
                :overlap
            ] != history[:overlap]:
                raise ValueError("Nonidentical paired evidence")
        try:
            if judge:
                key, decision, _ = judge(msgs)
                result["request_keys"].append(key)
                decision = cited_action(decision, visible(history, b))
                if not decision:
                    result["error"] = "missing_or_invalid_decision"
                    return result
            else:
                decision = dict(action="continue", reason="fixed")
            result["actions"].append(decision)
            if decision["action"] == "refer":
                result.update(status="early", early=True)
                return result
            if release:
                release(target, 4 * (t + 2))
            start = time.perf_counter()
            state = expand(state, target, source, lock, root)
            result["tool_ms"].append(round((time.perf_counter() - start) * 1000, 4))
            history.append(state)
            if (
                reference is not None
                and t + 1 < len(reference["history"])
                and reference["history"][t + 1] != state
            ):
                raise RuntimeError("Nonidentical paired observation")
            result["rounds"] = t + 1
        except Paused as error:
            result["paused"] = True
            result["error"] = str(error)
            return result
        except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            result["error"] = type(exc).__name__
            return result
        if not in_band(state["p"], b):
            result.update(status="exit", early=False)
            return result
    result.update(status="cap", early=False)
    return result


def target_label(trace):
    return {"exit": False, "cap": True}.get(trace["status"])


def fingerprint(params, records):
    clean = [{k: v for k, v in record.items() if k != "tool_ms"} for record in records]
    return digest(canonical([params, clean]).encode())


def save_trace(path, params, records):
    signature = fingerprint(params, records)
    if path.is_file():
        saved = read_json(path)
        if saved.get("signature"):
            if saved["signature"] != signature or fingerprint(params, saved["records"]) != signature:
                raise ValueError("Cannot overwrite a completed decision path")
            return
    save_json(path, dict(params, signature=signature, records=records))


def experiment(snap, lib, mode, *, judge=None, limit=None, finalize_incomplete=False):
    from .phase11_benchmark import verify_snapshot

    verify_snapshot(snap)
    fold = snap["lock"]["fold"]
    if (
        mode not in ("full", "local")
        or (mode == "local" and judge is not None)
        or (mode == "full") != (snap["lock"]["main"] == MAIN)
    ):
        raise ValueError("School controller reserved for full model")
    if digest(canonical(lib["parts"]).encode()) != snap["lock"]["fit_library"]:
        raise ValueError("Library split changed")
    folder = WORK / mode / fold
    root = folder / "knowledge"
    kb, root = prepare_knowledge(root)
    b = band(snap["rows"], snap["lock"]["k"])
    by_id = {r["id"]: r for r in snap["rows"]}
    a_records, b_records = [], []
    for did in b["ids"]:
        r = by_id[did]
        src = lib["rows"][str(did)]
        a = run_path(r, src, snap["lock"], root, b)
        for h in a["history"][1:]:
            expected = r["prob"]["Round" + str(h["round"])]
            if abs(h["p"] - expected) > 1.0e-10:
                raise ValueError("Replay differs from frozen fold")
        a_records.append(a)
    params = dict(
        run_id=snap["run_id"],
        band=b,
        corpus=kb["corpus_hash"],
        round_limit=ROUNDS,
        timing="prefetched_bm25_v1",
        evidence=digest(canonical(lib["rows"]).encode()),
    )
    save_trace(folder / "arm_A.json", params, a_records)
    if judge is not None:
        params["judge_prompt"] = digest(JUDGE_PROMPT.encode())
        for a in a_records:
            did = a["id"]
            r = by_id[did]
            rec = run_path(r, lib["rows"][str(did)], snap["lock"], root, b, judge=judge, reference=a)
            b_records.append(rec)
            if not finalize_incomplete:
                save_json(folder / "arm_B.partial.json", dict(params, records=b_records))
            if b_records[-1].get("paused"):
                raise Paused("Unresolved controller action: " + b_records[-1]["error"])
            if limit and len(b_records) >= limit:
                return
        if finalize_incomplete:
            params["incomplete_snapshot"] = True
            sig = fingerprint(params, b_records)
            save_trace(folder / ("incomplete_" + sig + ".json"), params, b_records)
            save_json(folder / "arm_B.incomplete.json", dict(params, signature=sig, records=b_records))
        else:
            save_trace(folder / "arm_B.json", params, b_records)
    print(
        fold,
        "gray",
        len(a_records),
        "persistent",
        sum(t["status"] == "cap" for t in a_records),
        "unknown",
        sum(target_label(t) is None for t in a_records),
        "judged",
        len(b_records),
    )
