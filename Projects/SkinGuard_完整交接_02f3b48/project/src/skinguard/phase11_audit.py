"""Read-only evidence checks. The only numeric operation here is verified replay after feedback."""

import math
from copy import deepcopy

from scipy.special import expit

from .phase11_archive import seal
from .phase11_fit import FUS, MAIN, NUM, RAG, RAW, apply_linear


def prediction(archive, did):
    row, lock = archive.row(did), archive.lock
    main = row["main"]
    z = row["score"][main]
    return dict(
        arm=main,
        score=z,
        probability=row["prob"][main],
        positive=row["positive"][main],
        threshold=lock["op"][main]["threshold"],
        estimate=row["est"],
        offset=lock["cal"][main]["delta"][row["est"]],
        first=row["score"][RAW],
        first_threshold=lock["op"][RAW]["threshold"],
        numeric=row["score"][NUM],
        numeric_threshold=lock["op"][NUM]["threshold"],
        vlm=row["score"].get(RAG),
        vlm_threshold=lock["op"].get(RAG, {}).get("threshold"),
        initial_negative=row["initial_negative"],
        rank=row["rank"],
        selected=row["selected"][main],
        k=lock["k"],
        queue_sha=archive.queue,
    )


def warnings(row):
    return [k for k in ("ood_warning", "conflict", "unstable") if row[k]]


def report(artifact, flags):
    p = artifact["prediction"]
    return dict(
        case=artifact["target"]["id"],
        run_id=artifact["run_id"],
        arm=p["arm"],
        reference_ids=[r["id"] for r in artifact["refs"]],
        directions=[v["key"] for v in artifact["ab"]],
        probability=p["probability"],
        score=p["score"],
        threshold=p["threshold"],
        label_at_threshold=p["positive"],
        rank=p["rank"],
        selected=p["selected"],
        unresolved_warnings=flags,
        scope="research_only",
        may_modify_numeric_risk=False,
    )


def materialize(archive, did):
    a = dict(
        run_id=archive.run,
        fold=archive.fold,
        archive_sha=archive.sha,
        target=archive.target(did),
        refs=archive.references(did),
        ab=archive.directions(did),
        prediction=prediction(archive, did),
    )
    a["report"] = report(a, warnings(archive.row(did)))
    return a


def same(a, b):
    try:
        return seal(a) == seal(b)
    except (TypeError, ValueError):
        return False


def source_unavailable(archive, did, count=4):
    try:
        archive.verify_files(did, count)
        archive.verify_knowledge()
    except (OSError, KeyError, ValueError):
        return True
    return False


def repair_root(defects, item, flags):
    """Allow one independent cause, including a report built from that faulty input."""
    if not defects or {"version_mismatch", "source_unavailable"} & set(defects):
        return None
    if len(defects) == 1:
        return defects[0]
    if len(defects) != 2 or "report_mismatch" not in defects:
        return None
    try:
        if same(item["report"], report(item, flags)):
            return next(k for k in defects if k != "report_mismatch")
    except (KeyError, TypeError, IndexError):
        pass
    return None


def audit(archive, did, item):
    """Check the candidate against ordinary batch provenance. No injection labels or outcomes."""
    trusted = materialize(archive, did)
    defects = []
    if not isinstance(item, dict) or any(
        item.get(k) != trusted[k] for k in ("run_id", "fold", "archive_sha")
    ):
        return dict(
            defects=["version_mismatch"], warnings=[], block=True, repairable=False, root_cause=None
        )
    if not same(item.get("target"), trusted["target"]):
        defects.append("target_identity")
    refs = item.get("refs")
    if (
        not isinstance(refs, list)
        or len(refs) != 4
        or any(not isinstance(r, dict) or type(r.get("id")) != int for r in refs)
    ):
        defects.append("malformed_refs")
    else:
        ids = [r["id"] for r in refs]
        if len(set(ids)) != 4:
            defects.append("duplicate_ref")
        if not set(ids) <= archive.library or did in ids:
            defects.append("foreign_ref")
        if len(set(ids)) == 4 and set(ids) <= archive.library and not same(refs, trusted["refs"]):
            defects.append("reference_mismatch")
    signals = item.get("ab")
    if not same(signals, trusted["ab"]):
        unavailable = (
            not isinstance(signals, list)
            or len(signals) != len(trusted["ab"])
            or any(
                not isinstance(d, dict) or any(d.get(k) is None for k in ("key", "direction", "a", "b"))
                for d in signals
            )
        )
        defects.append("ab_missing" if unavailable else "ab_mismatch")
    if not same(item.get("prediction"), trusted["prediction"]):
        defects.append("prediction_mismatch")
    if not same(item.get("report"), trusted["report"]):
        defects.append("report_mismatch")
    if source_unavailable(archive, did):
        defects.append("source_unavailable")
    flags = warnings(archive.row(did))
    root = repair_root(defects, item, flags)
    return dict(
        defects=defects, warnings=flags, block=bool(defects), repairable=bool(root), root_cause=root
    )


def replay_prediction(archive, did, item):
    """Compute the signed directions, frozen linear prediction and group shift again."""
    row, lock = archive.row(did), archive.lock
    p = prediction(archive, did)
    z = p["numeric"]
    if p["arm"] == MAIN:
        fwd, swp = item["ab"]
        vlm = ((fwd["a"] - fwd["b"]) + (swp["b"] - swp["a"])) / 2
        if vlm != p["vlm"] or not math.isfinite(vlm):
            raise ValueError("Cannot reproduce the original pair")
        z = float(apply_linear(lock["linear"][FUS], [z, vlm]))
    z -= p["offset"]
    if (
        not math.isclose(z, p["score"], abs_tol=1.0e-12, rel_tol=0.0)
        or not math.isclose(float(expit(z)), p["probability"], abs_tol=1.0e-12, rel_tol=0.0)
        or (z >= p["threshold"]) != p["positive"]
    ):
        raise ValueError("Inconsistent calibrated prediction")
    # Preserve the original batch vectorization's last bit after the scalar check.
    others = [r for i, r in archive.rows.items() if i != did and r["initial_negative"]]
    rank = None
    if row["initial_negative"]:
        rank = 1 + sum((-r["score"][row["main"]], r["id"]) < (-p["score"], did) for r in others)
    if rank != p["rank"] or (rank is not None and rank <= p["k"]) != p["selected"]:
        raise ValueError("Queue drift")
    return p


def repair(archive, did, item, defect, *, prior_defects=()):
    """Restore one confirmed dependency chain against verified sources. No live inference."""
    review = audit(archive, did, item)
    restored_source = (
        defect == "source_unavailable"
        and list(prior_defects) == ["source_unavailable"]
        and not review["defects"]
    )
    if not restored_source and (not review["repairable"] or review["root_cause"] != defect):
        raise ValueError("No single matching, verified defect")
    x = deepcopy(item)
    steps = []
    excluded = []
    target = defect == "target_identity" or restored_source
    refs = target or defect in ("duplicate_ref", "foreign_ref", "reference_mismatch", "malformed_refs")
    if target:
        x["target"] = archive.target(did, verify=True)
        archive.revalidate_visual(did)
        steps.extend(["verify_target", "revalidate_visual_cache"])
    if refs:
        if defect == "foreign_ref":
            excluded = sorted({r["id"] for r in x["refs"]} - archive.library)
        x["refs"] = archive.references(did, recalculate=True)
        steps.append("reretrieve_original_library")
    if archive.mode == "full" and (refs or defect in ("ab_missing", "ab_mismatch")):
        trusted = archive.directions(did)
        seq = x.get("ab")
        if not isinstance(seq, list):
            seq = []
        # Only an unchanged request may reuse a single direction.
        damaged = [i for i in range(2) if refs or i >= len(seq) or not same(seq[i], trusted[i])]
        if len(seq) != 2 and len(seq) > 1:
            damaged = [0, 1]
        original = archive.directions(did, verify=damaged)
        x["ab"] = [original[i] if i in damaged else seq[i] for i in range(2)]
        steps.extend("restore_" + original[i]["direction"] for i in damaged)
        steps.append("verify_pair")
    if defect != "report_mismatch":
        # Never score an invalid target, reference or A/B record.
        remain = audit(archive, did, x)["defects"]
        if set(remain) - {"prediction_mismatch", "report_mismatch"}:
            raise ValueError("Unsafe evidence")
        x["prediction"] = replay_prediction(archive, did, x)
        steps.extend(["rescore_locked", "check_rank"])
    x["report"] = report(x, warnings(archive.row(did)))
    steps.append("rebuild_report")
    checked = audit(archive, did, x)
    if checked["block"]:
        raise ValueError("Repair failed re-audit")
    return x, dict(
        steps=steps + ["reaudit"],
        excluded_ref_ids=excluded,
        physical_calls=0,
        source="verified_local_replay",
        old_sha=seal(item),
        new_sha=seal(x),
        hypothetical_rank=x["prediction"]["rank"],
        queue_frozen=True,
    )
