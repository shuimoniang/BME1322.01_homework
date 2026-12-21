"""Offline two-way logits. Model output never controls the frozen protocol."""

import argparse
import json
import time
import math
from itertools import product
from PIL import Image, ImageOps
import torch
import transformers as tf
from protocol import *


def images(r):
    assert len(r["refs"]) == 4 and len(r["images"]) == 5
    result = []
    for i, h in zip([r["id"], *r["refs"]], r["images"]):
        assert sha(image_path(i)) == h
        with Image.open(image_path(i)) as im:
            result.append(
                ImageOps.pad(im.convert("RGB"), (320, 320), Image.Resampling.BICUBIC)
            )
    return result


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pilot", "full", "verify"])
    ap.add_argument("rank", nargs="?", type=int, default=0)
    ap.add_argument("size", nargs="?", type=int, default=1)
    args = ap.parse_args()
    if args.size < 1 or not 0 <= args.rank < args.size:
        ap.error('size must be positive and rank must be in [0, size)')
    (RUN / 'cache').mkdir(parents=True, exist_ok=True)
    cfg = json.loads((REPORT / "manifest.json").read_text())
    rows = json.loads((RUN / "inputs.json").read_text())
    assert digest(rows) == cfg["fingerprint"] and tf.__version__ == cfg["transformers"]
    assert MODEL.name == REV and cfg["model"].endswith(REV)
    proc = tf.AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    tok = proc.tokenizer
    tok.padding_side = "left"
    ab = [tok.encode(k, add_special_tokens=False) for k in "AB"]
    assert ab == [[32], [33]]
    library = cards()
    if args.stage == "pilot":
        rows = [r for r in rows if r["pilot"]]
    model = None
    seen = set()
    hits = 0
    count = 0
    for j, r in enumerate(rows):
        jobs = []
        assert len(r["refs"]) == 4 and len(r["images"]) == 5
        for i, h in zip([r["id"], *r["refs"]], r["images"]):
            assert sha(image_path(i)) == h
        for arm, rev in product(ARMS, [0, 1]):
            m = message(r, arm, rev, library)
            k = key(r, m)
            if k in seen:
                continue
            seen.add(k)
            if j % args.size != args.rank:
                continue
            msg = proc.apply_chat_template(
                m, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            assert msg.count("<|image_pad|>") == 5
            tokens = tok.encode(msg, add_special_tokens=False)
            for letter, t in zip("AB", ab):
                assert tok.encode(msg + letter, add_special_tokens=False) == tokens + t
            path = RUN / "cache" / (k + ".json")
            if path.exists():
                a = json.loads(path.read_text())
                assert a["key"] == k and a["prompt"] == digest(msg) and a["rev"] == rev
                assert math.isfinite(a["a"]) and math.isfinite(a["b"])
                assert a["d"] == (a["a"] - a["b"]) * (1 if rev else -1)
                hits += 1
                continue
            assert args.stage != "verify"
            jobs.append((msg, rev, k, path))
        if not jobs:
            continue
        if model is None:
            model = tf.Qwen3_5ForConditionalGeneration.from_pretrained(
                MODEL, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
            ).eval()
        start = time.monotonic()
        imgs = images(r)
        x = proc(
            text=[a[0] for a in jobs],
            images=imgs * len(jobs),
            padding=True,
            return_tensors="pt",
        ).to("cuda")
        assert x.image_grid_thw.tolist() == [[1, 20, 20]] * (5 * len(jobs))
        assert (x.input_ids[:, -1] == x.input_ids[0, -1]).all()
        logits = model(**x, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        scores = logits[:, [32, 33]].tolist()
        tops = logits.argmax(-1).tolist()
        results = []
        for (a, b), top, (_, rev, _, _) in zip(scores, tops, jobs):
            assert math.isfinite(a) and math.isfinite(b) and math.isfinite(a - b)
            results.append(dict(a=a, b=b, d=(a - b if rev else b - a), top=top))
        dt = time.monotonic() - start
        assert len(results) == len(jobs)
        for (msg, rev, k, path), res, n in zip(
            jobs, results, x.attention_mask.sum(-1).tolist()
        ):
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(
                        key=k,
                        prompt=digest(msg),
                        rev=rev,
                        seconds=dt / len(jobs),
                        tokens=n,
                        **res,
                    ),
                    ensure_ascii=False,
                )
            )
            tmp.replace(path)
        count += len(jobs)
        if (j // args.size) % 20 == 0:
            print("row", j, "computed", count, "hits", hits, flush=True)
    print(args.stage, "complete", count, hits, len(seen), flush=True)
    if args.stage in ["full", "verify"]:
        assert len(seen) == cfg["directions"]


if __name__ == "__main__":
    main()
