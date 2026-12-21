"""Freeze the five-fold audit allocation without reading predictions, audit flags or truth."""

import numpy as np

from .phase11_data import SEED, WORK, canonical, digest, read_json, save_json

FAULTS = ("target_identity", "duplicate_ref", "foreign_ref", "ab_missing", "report_mismatch")


def allocation(study, images):
    rng = np.random.default_rng(SEED)
    records = []
    for i in range(1, 6):
        name = f"cv{i}"
        ids = sorted(study["folds"][name]["parts"]["outer"]["targets"])
        if len(ids) < 50:
            raise ValueError("Insufficient distinct audit targets")
        idx = rng.permutation(ids).tolist()
        for j, did in enumerate(idx[:50]):
            group = "development" if j < 4 else "normal" if j < 24 else "injected" if j < 44 else "natural"
            fault = FAULTS[(j - 24) // 4] if group == "injected" else None
            records.append(dict(fold=name, id=did, group=group, fault=fault, sha=images[str(did)]))
    if len({r["id"] for r in records}) != 250 or len({r["sha"] for r in records}) != 250:
        raise ValueError("Duplicate audit source")
    return dict(seed=SEED, n=250, records=records, digest=digest(canonical(records).encode()))


def freeze():
    data = allocation(read_json(WORK / "study.json"), read_json(WORK / "features.json")["images"])
    path = WORK / "audit_allocation.json"
    if path.exists() and read_json(path) != data:
        raise ValueError("Audit allocation drift")
    if not path.exists():
        save_json(path, data)
    print("Frozen source allocation:", data["n"], data["digest"])
    return data


if __name__ == "__main__":
    freeze()
