"""Independent fixed-allocation scorer. Never import this module from prediction or the live judge."""

import csv
from collections import Counter
from copy import deepcopy

from .phase11_archive import Archive, seal
from .phase11_audit import audit, materialize
from .phase11_data import WORK, digest, read_json, save_json
from .phase11_metrics import CV, ratio
from .phase11_sampling import FAULTS, freeze
from .phase11_workflow import CaseStore


def inject(arc, did, original, kind):
    """Only alter a copy; there are no fault flags inside the candidate artifact."""
    x = deepcopy(original)
    if kind == "target_identity":
        # Bind the wrong actual file to the requested identity.
        other = next(i for i in arc.rows if i != did)
        wrong = arc.target(other)
        x["target"].update(sha=wrong["sha"], crop_sha=wrong["crop_sha"])
    elif kind == "duplicate_ref":
        x["refs"][2] = dict(x["refs"][0])
    elif kind == "foreign_ref":
        other = next(i for i in arc.rows if i != did)
        x["refs"][1].update(id=other, sha=arc.target(other)["crop_sha"])
    elif kind == "ab_missing":
        del x["ab"][did % 2]["b"]
    elif kind == "report_mismatch":
        x["report"]["reference_ids"][1] = did
    elif kind is not None:
        raise ValueError("Unregistered fault")
    return x


def expected_steps(did, kind):
    if kind == "report_mismatch":
        return ["rebuild_report", "reaudit"]
    steps = []
    if kind == "target_identity":
        steps += ["verify_target", "revalidate_visual_cache"]
    if kind == "ab_missing":
        steps += ["restore_forward" if did % 2 == 0 else "restore_swap"]
    else:
        steps += ["reretrieve_original_library", "restore_forward", "restore_swap"]
    return steps + ["verify_pair", "rescore_locked", "check_rank", "rebuild_report", "reaudit"]


def hash_files(paths):
    return {str(p.relative_to(WORK)): digest(p.read_bytes()) for p in paths}


def assign(records, arcs, folder):
    """Score manifest is locked before the first audit; no replacement sampling."""
    expected = []
    packets = []
    for allocation in records:
        kind, did, fold = allocation["fault"], allocation["id"], allocation["fold"]
        g = allocation["group"]
        arc = arcs[fold]
        item = materialize(arc, did)
        if allocation["sha"] != item["target"]["sha"]:
            raise ValueError("Allocation source drift")
        if g == "development":
            continue
        if g == "natural":
            clean = deepcopy(item)
            clean["report"].pop("unresolved_warnings")
            packets.append(dict(blind_id=f"check-{len(packets) + 1:02d}", artifact=clean))
            continue
        expected.append(
            dict(
                id=did,
                fold=fold,
                kind=kind,
                original=seal(item),
                preserved_queue=item["prediction"]["queue_sha"],
                steps=expected_steps(did, kind) if kind is not None else [],
            )
        )
    target = folder / "expected.json"
    if target.exists() and read_json(target) != expected:
        raise ValueError("Reference artifact changed")
    if not target.is_file():
        save_json(target, expected)
    save_json(folder / "natural_blind.json", packets)
    for r in ("A", "B"):
        path = folder / ("reviewer_" + r + ".csv")
        if path.exists():
            continue
        with path.open("x", newline="", encoding="utf-8-sig") as out:
            writer = csv.writer(out)
            writer.writerow(
                [
                    "blind_id",
                    "identity_and_order",
                    "response_integrity",
                    "report_support",
                    "defect_type_or_none",
                    "uncertain",
                    "evidence_note",
                ]
            )
            for obj in packets:
                writer.writerow([obj["blind_id"]] + [""] * 6)
    return expected


def grade(arc, spec, store):
    did, kind = spec["id"], spec["kind"]
    pristine = materialize(arc, did)
    x = inject(arc, did, pristine, kind)
    if (seal(x) == spec["original"]) != (kind is None):
        raise ValueError("Injection failed")
    key = store.start(arc, did, variant="controlled_study", candidate=x, policy="audit")
    before = store.read(key)["automatic_v1"]
    found = before["inspection"]["defects"]
    result = dict(
        id=did,
        fold=arc.fold,
        kind=kind,
        observed=found,
        flagged=bool(found),
        exact=found == ([kind] if kind else []),
        injected=bool(kind),
        case_key=key,
        restored=False,
        modified=False,
        v1_overwritten=False,
        unexpected_scoring=False,
        warnings=before["inspection"]["warnings"],
    )
    if found:
        # Simulated operator confirms only a real, independently verifiable defect.
        if kind and found == [kind]:
            feedback = store.feedback(
                arc,
                key,
                parent=1,
                receipt="confirm-1",
                kind="confirm_defect",
                source="simulated",
                defect=kind,
            )
            result["feedback"] = feedback["status"]
    elif not kind:
        store.feedback(arc, key, parent=1, receipt="accept-1", kind="accept", source="simulated")
    after = store.read(key)
    v = after["state"]
    result.update(
        v1_overwritten=(before != after["automatic_v1"] or before["artifact"] != x),
        modified=v["version"] != 1,
        unexpected_scoring=bool(
            kind
            and (
                before["decision"]["status"] != "blocked_evidence" or before["budget"]["external_attempts"]
            )
        ),
    )
    if kind and result["modified"]:
        hist = after["trace"]
        result.update(replayed=v["change"].get("steps", []))
        result["restored"] = bool(
            seal(v["artifact"]) == spec["original"]
            and result["replayed"] == spec["steps"]
            and len(after["report_history"]) == 2
            and len(after["human_feedback_history"]) == 1
            and v["version"] == 2
            and v["parent"] == 1
            and v["budget"]["external_attempts"] == 0
            and v["artifact"]["prediction"]["queue_sha"] == spec["preserved_queue"]
            and not v["inspection"]["defects"]
            and not result["v1_overwritten"]
            and v["inspection"]["warnings"] == before["inspection"]["warnings"]
            and sum(e["kind"] == "replay_claimed" for e in hist) == 1
            and sum(e["kind"] == "targeted_replay" for e in hist) == 1
            and sum(e["kind"] == "version_saved" for e in hist) == 2
        )
    return result


def summarize(results):
    n = sum(r["kind"] is not None for r in results)
    normal = len(results) - n
    tp = sum(r["kind"] is not None and r["exact"] for r in results)
    fp = sum(bool(r.get("flagged")) and not r["exact"] for r in results)
    normal_fp = sum(bool(r.get("flagged")) and r["kind"] is None for r in results)
    fn = n - tp
    detect = {k: sum(r["kind"] == k and r["exact"] for r in results) for k in FAULTS}
    repaired = {k: sum(r["kind"] == k and r["restored"] for r in results) for k in FAULTS}
    repaired_total = sum(repaired.values())
    failed = sum("error" in r for r in results)
    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    unwanted = sum(r["modified"] and r["kind"] is None for r in results)
    overwritten = sum(r["v1_overwritten"] for r in results)
    unsafe = sum(bool(r.get("unexpected_scoring")) for r in results)
    passed = bool(
        n == normal == 100
        and (precision or 0) >= 0.95
        and (recall or 0) >= 0.95
        and min(detect.values()) >= 18
        and normal_fp <= 2
        and repaired_total >= 95
        and unwanted == overwritten == unsafe == failed == 0
    )
    return dict(
        injected=n,
        normal=normal,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        normal_fp=normal_fp,
        detected=detect,
        repaired=repaired,
        restored=repaired_total,
        normal_modified=unwanted,
        v1_overwritten=overwritten,
        unexpected_scoring=unsafe,
        unavailable=failed,
        passed=passed,
        online_repairs=0,
        feedback="simulated",
        natural_assigned=30,
        natural_completed=0,
        natural_recall=None,
    )


def controlled(*, pilot=False):
    selection = freeze()
    names = ["cv1"] if pilot else CV
    records = [r for r in selection["records"] if r["fold"] in names]
    if pilot and selection["digest"] != "78df8910091ec6790d4a8006b71585c0563abee1cb1200ee475bd5c174813a4a":
        raise ValueError("Unregistered pilot audit cohort")
    folder = WORK / "full" / ("pilot_audit" if pilot else "audit")
    folder.mkdir(parents=True, exist_ok=True)
    store = CaseStore(folder / "experiment.sqlite")
    arcs = {name: Archive("full", name) for name in names}
    heads = [a.folder / "automatic.json" for a in arcs.values()]
    output = WORK / "full" / ("pilot_metrics" if pilot else "cv_metrics")
    files = heads + [output / n for n in read_json(output / "manifest.json")["files"]]
    before = hash_files(files)
    trials = assign(records, arcs, folder)
    results = []
    for task in trials:
        try:
            results.append(grade(arcs[task["fold"]], task, store))
        except (ValueError, KeyError, IndexError, OSError, TypeError) as error:
            results.append(
                dict(
                    id=task["id"],
                    fold=task["fold"],
                    kind=task["kind"],
                    error=type(error).__name__,
                    modified=False,
                    v1_overwritten=False,
                    exact=False,
                    restored=False,
                )
            )
    out = summarize(results)
    out["selection"] = selection["digest"]
    out["runs"] = [a.run for a in arcs.values()]
    out["observations_sha"] = seal(results)
    out["expected_sha"] = seal(trials)
    out["automatic_unchanged"] = before == hash_files(files)
    clean = Counter()
    for fold, arc in arcs.items():
        for did in arc.rows:
            result = audit(arc, did, materialize(arc, did))
            clean.update(["checked"] + result["warnings"] + result["defects"])
            if result["block"]:
                clean["blocked"] += 1
    out["routine_checks"] = dict(clean)
    if pilot:
        out.update(
            scope="pilot_cv1",
            passed=None,
            natural_assigned=sum(r["group"] == "natural" for r in records),
            per_fault=dict(Counter(r["fault"] for r in records if r["group"] == "injected")),
        )
        if (
            not out["automatic_unchanged"]
            or clean["checked"] != 131
            or clean["blocked"]
            or out["per_fault"] != {k: 4 for k in FAULTS}
            or out["normal"] != 20
            or out["natural_assigned"] != 6
        ):
            raise ValueError("Invalid pilot allocation or changed automatic results")
    else:
        out["passed"] &= out["automatic_unchanged"] and clean["checked"] == 651 and not clean["blocked"]
    save_json(folder / "observations.json", results)
    save_json(folder / "isolated_files.json", before)
    save_json(folder / "summary.json", out)
    print(out)
    return out
