"""Build a label-blind, fold-specific source for local audit and deterministic replay.

Only the offline compiler reads training reference labels. The local API reads one
prepared batch. The evaluation table is neither loaded nor an input to feedback.
"""

import base64
import csv
import io
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
from PIL import Image

from .phase11_benchmark import load_snapshots
from .phase11_collect import encoded, ranked_pairs
from .phase11_data import (
    CROP_BOX,
    DDI_ROOT,
    FILES,
    METADATA_SHA,
    WORK,
    canonical,
    combined_norm_vecs,
    digest,
    read_json,
    save_json,
)
from .phase11_decision import PreparedKnowledge, band, prepare_knowledge, validate_panel
from .phase11_fit import NUM
from .phase11_transport import LEDGER, Ledger
from .vlm_audit import preprocess_image


def seal(obj):
    return digest(canonical(obj).encode())


def compile_archive(snap, lib, mode, ledger=None):
    fold = snap["lock"]["fold"]
    lock = snap["lock"]
    source = read_json(WORK / "features.json")
    outer = lib["parts"]["outer"]
    f = set(lock["fit_indices"])
    e = {r["id"] for r in snap["rows"]}
    if (
        outer["library"] != lock["fit_indices"]
        or set(outer["targets"]) != e
        or f & e
        or seal(lib["parts"]) != lock["fit_library"]
    ):
        raise ValueError("Batch or source-library mismatch")
    raw = (DDI_ROOT / "ddi_metadata.csv").read_bytes()
    if digest(raw) != METADATA_SHA:
        raise ValueError("Metadata revision changed")
    images = {}
    for m in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        did = int(m["DDI_ID"])
        if did not in f | e:
            continue
        item = dict(name=m["DDI_file"], sha=source["images"][str(did)])
        if (
            Path(item["name"]).name != item["name"]
            or digest((FILES / item["name"]).read_bytes()) != item["sha"]
        ):
            raise ValueError("Invalid source image")
        if did in f:
            if m["malignant"].lower() not in ("true", "false", "0", "1"):
                raise ValueError("Training reference lacks class")
            item["class"] = int(m["malignant"].lower() in ("true", "1"))
        images[str(did)] = item
    vpath = WORK / fold / "vision.npz"
    vis = read_json(WORK / fold / "vision.json")
    if digest(vpath.read_bytes()) != vis["file"] or lock["vision"] != vis["stamp"]:
        raise ValueError("Vision snapshot differs")
    calls = read_json(WORK / fold / "signals.json") if mode == "full" else {}
    records = {}
    for row in snap["rows"]:
        did = row["id"]
        src = lib["rows"][str(did)]
        ids, sim = src["refs"], src["similarities"]
        validate_panel(ids, sim, f, did)
        if (
            len(ids) != 12
            or ids[:4] != row["refs"]
            or sim[:4] != row["sim"]
            or [images[str(i)]["class"] for i in ids] != [1, 0] * 6
            or images[str(did)]["sha"] != row["image_sha"]
        ):
            raise ValueError("Frozen source mismatch")
        for i in [did] + ids:
            m = images[str(i)]
            if "view_sha" not in m:
                m["view_sha"] = encoded(m["name"], i == did)[1]
        ab = []
        if mode == "full":
            rec = calls[str(did)]
            if len(rec["keys"]) != 2 or rec["top_k"] != 20 or rec["s"] != sum(row["ab"]) / 2:
                raise ValueError("Wrong A/B signal")
            for j, key in enumerate(rec["keys"]):
                hit = ledger.cached(key)
                if not hit or (hit["a"] - hit["b"]) * (1 - 2 * j) != row["ab"][j]:
                    raise ValueError("Missing matching signed direction")
                ab.append(dict(direction=["forward", "swap"][j], key=key, **hit))
        records[str(did)] = dict(source=src, ab=ab)
    folder = WORK / mode / fold
    kb, _ = prepare_knowledge(folder / "knowledge")
    body = dict(
        protocol="sg11-evidence-v2",
        run_id=snap["run_id"],
        mode=mode,
        fold=fold,
        knowledge=kb,
        images=images,
        records=records,
        feature_sha=source["sha"],
        vision_sha=vis["file"],
        metadata_sha=METADATA_SHA,
        band=band(snap["rows"], lock["k"]),
    )
    path = folder / "archive.json"
    packet = dict(content=body, sha=seal(body))
    if path.exists() and read_json(path) != packet:
        raise ValueError("Refuse to replace a different evidence archive")
    if not path.exists():
        save_json(path, packet)
    return packet["sha"]


def build_archives(mode, names):
    from .phase11_collect import manifest
    from .phase11_data import load_inputs

    snaps = load_snapshots(mode, names)
    libs = manifest(*load_inputs())
    ledger = Ledger() if mode == "full" else None
    for s in snaps:
        fold = s["lock"]["fold"]
        print(fold, compile_archive(s, libs[fold], mode, ledger), flush=True)


class Archive:
    def __init__(self, mode, fold):
        if mode not in ("local", "full") or fold not in ("cv1", "cv2", "cv3", "cv4", "cv5", "test90"):
            raise ValueError("Unregistered batch")
        self.mode, self.fold = mode, fold
        self.folder = WORK / mode / fold
        self.snap = load_snapshots(mode, [fold])[0]
        self.lock = self.snap["lock"]
        packet = read_json(self.folder / "archive.json")
        body = packet["content"]
        self.sha = packet["sha"]
        self.run = self.snap["run_id"]
        if (
            self.sha != seal(body)
            or body["run_id"] != self.run
            or body["metadata_sha"] != METADATA_SHA
            or body["mode"] != mode
            or body["fold"] != fold
        ):
            raise ValueError("Untrusted audit archive")
        self.body = body
        self.band = body["band"]
        self.kb = PreparedKnowledge(self.folder / "knowledge")
        self.verify_knowledge()
        self.rows = {r["id"]: r for r in self.snap["rows"]}
        self.library = set(self.lock["fit_indices"])
        if (
            self.library & set(self.rows)
            or self.band != band(self.snap["rows"], self.lock["k"])
            or set(map(int, body["records"])) != set(self.rows)
        ):
            raise ValueError("Wrong batch boundaries")
        self.queue = seal([(r["id"], r["rank"], r["selected"][r["main"]]) for r in self.snap["rows"]])

    def verify_knowledge(self):
        stamp = self.body["knowledge"]
        if (
            digest((self.folder / "knowledge" / "corpus.json").read_bytes()) != stamp["corpus_hash"]
            or seal(self.kb.results) != stamp["ordered_sha"]
        ):
            raise ValueError("Knowledge revision mismatch")
        return self.kb

    def row(self, did):
        if type(did) != int or did not in self.rows:
            raise KeyError("Unknown target")
        return self.rows[did]

    def source(self, did):
        self.row(did)
        return self.body["records"][str(did)]["source"]

    def image_info(self, did):
        return self.body["images"][str(did)]

    def verify_files(self, did, count=4):
        """Check physical inputs at release time, including only the panel available so far."""
        ids = self.source(did)["refs"][:count]
        if count not in (4, 8, 12) or len(ids) != count or not set(ids) <= self.library:
            raise ValueError("Incomplete panel")
        for i in [did] + ids:
            img = self.image_info(i)
            name = img["name"]
            if Path(name).name != name or digest((FILES / name).read_bytes()) != img["sha"]:
                raise ValueError("Physical source unavailable")
        return True

    def view(self, did, *, original=False):
        img = self.image_info(did)
        path = FILES / img["name"]
        if Path(img["name"]).name != img["name"]:
            raise ValueError("Unexpected image name")
        buf = path.read_bytes()
        if digest(buf) != img["sha"]:
            raise ValueError("Unverified image identity")
        target = did in self.rows
        with Image.open(io.BytesIO(buf)) as src:
            b, sha = preprocess_image(
                src,
                crop=CROP_BOX if target and not original else None,
                max_side=512 if target else 384,
                jpeg_quality=95 if target else 90,
            )
        if not original and sha != img["view_sha"]:
            raise ValueError("Rendered input changed")
        return base64.b64decode(b)

    def target(self, did, *, verify=False):
        row = self.row(did)
        item = self.image_info(did)
        if verify:
            self.view(did)
        if item["sha"] != row["image_sha"]:
            raise ValueError("Inconsistent target SHA")
        return dict(id=did, sha=item["sha"], crop_sha=item["view_sha"], crop=list(CROP_BOX))

    def references(self, did, *, recalculate=False):
        r = self.row(did)
        ids, sim = r["refs"], r["sim"]
        validate_panel(ids, sim, self.library, did)
        if recalculate:
            # Rerank the legal F library from the verified feature file. No replacement supplied by the user.
            features = WORK / "features.npz"
            if digest(features.read_bytes()) != self.body["feature_sha"]:
                raise ValueError("Feature cache changed")
            with np.load(features) as a:
                all_ids = a["ddi_ids"]
                train = np.flatnonzero(np.isin(all_ids, self.lock["fit_indices"]))
                target = int(np.flatnonzero(all_ids == did).item())
                y = np.full(len(all_ids), -1)
                y[train] = [self.image_info(int(i))["class"] for i in all_ids[train]]
                vec = combined_norm_vecs(a, np.arange(len(all_ids)))
                # Evaluate only this target. Preserve the original class, tie and validation rules.
                affinities = np.full(len(all_ids), np.nan)
                affinities[train] = vec[train] @ vec[target]
                idx = ranked_pairs(affinities, y, train, all_ids)[:4]
                if all_ids[idx].tolist() != ids or not np.allclose(
                    affinities[idx], sim, rtol=0, atol=1e-12
                ):
                    raise ValueError("Recomputed retrieval cannot be verified")
            for i in ids:
                self.view(i)
        return [
            dict(id=i, similarity=s, role=self.image_info(i)["class"], sha=self.image_info(i)["view_sha"])
            for i, s in zip(ids, sim)
        ]

    def directions(self, did, *, verify=()):
        r = self.row(did)
        ab = self.body["records"][str(did)]["ab"]
        if self.mode == "local":
            if ab:
                raise ValueError("Unexpected VLM response")
            return []
        if len(ab) != 2:
            raise ValueError("Unavailable paired response")
        for i in verify:
            import json

            with closing(sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
                rec = db.execute(
                    "SELECT result FROM attempts WHERE key=? AND status='ok' AND stage='p0'",
                    (ab[i]["key"],),
                ).fetchone()
                value = json.loads(rec[0]) if rec else None
            if not value or value != {k: ab[i][k] for k in ("a", "b")}:
                raise ValueError("Trusted response not recoverable")
        if [ab[0]["a"] - ab[0]["b"], ab[1]["b"] - ab[1]["a"]] != r["ab"]:
            raise ValueError("Direction mismatch")
        return [dict(v) for v in ab]

    def revalidate_visual(self, did):
        row = self.row(did)
        path = WORK / self.fold / "vision.npz"
        if digest(path.read_bytes()) != self.body["vision_sha"]:
            raise ValueError("Visual cache changed")
        with np.load(WORK / "features.npz") as a, np.load(path) as v:
            i = int(np.flatnonzero(a["ddi_ids"] == did).item())
            groups = ("12", "34", "56")
            if (
                float(v["stack"][i, 0]) != row["score"][NUM]
                or groups[int(np.argmax(v["tones"][i]))] != row["est"]
            ):
                raise ValueError("Visual evidence drift")
        return row["score"][NUM], row["est"]
