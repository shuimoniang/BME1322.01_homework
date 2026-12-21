"""Image-level DDI protocol. No data-dependent quantities are estimated on global OOF rows."""
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedKFold, train_test_split
from .vlm_audit import _to_rgb, peri_lesional_ita_stats

PROJECT = Path(__file__).resolve().parents[2]
DDI_ROOT = Path(os.environ.get("SKINGUARD_DDI_ROOT", r"D:\大三上\医学统计与数据分析\project\ddi_data"))
WORK = PROJECT / ".runtime" / "phase11"
FILES = DDI_ROOT / "Files_files"
EXCLUDE_IDS = {291, 292, 293, 297, 546}
TEST_QUOTA = {"12": {True: 7, False: 23}, "34": {True: 9, False: 21}, "56": {True: 7, False: 23}}
CAL_QUOTA = {"12": {True: 5, False: 10}, "34": {True: 5, False: 10}, "56": {True: 5, False: 10}}
SEED = 42
GROUPS = ("12", "34", "56")
CROP_BOX = (0.08, 0.08, 0.92, 0.92)
# Raw file revision for the registered protocol. Verified against all 651 historical metadata rows.
METADATA_SHA = 'a26ee40cb9766294c8bc4e3e62d9cd8bc1dd1fbca1881c28f724e41c827cdd2c'


def load_clean_split():
    raw = (DDI_ROOT / "ddi_metadata.csv").read_bytes()
    if digest(raw) != METADATA_SHA:
        raise ValueError("Metadata changed. Do not resplit or reveal labels from another revision.")
    df = pd.read_csv(BytesIO(raw))
    clean = df[~df["DDI_ID"].isin(EXCLUDE_IDS)].sort_values("DDI_ID").reset_index(drop=True)
    assert len(clean) == 651
    clean["skin_str"] = clean["skin_tone"].astype(str)
    clean["y"] = clean["malignant"].astype(int)

    rng = np.random.default_rng(SEED)
    test_ids = set()
    for tone, counts in TEST_QUOTA.items():
        for mal, k in counts.items():
            pool = clean.loc[(clean["skin_str"] == tone) & (clean["malignant"] == mal), "DDI_ID"].to_numpy()
            picked = rng.choice(pool, size=k, replace=False)
            test_ids.update(int(x) for x in picked)
    clean["split"] = np.where(clean["DDI_ID"].isin(test_ids), "test", "train")
    assert int((clean["split"] == "test").sum()) == 90
    assert int((clean["split"] == "train").sum()) == 561

    cal_rng = np.random.default_rng(SEED)
    cal_ids = set()
    train_only = clean[clean["split"] == "train"]
    for tone, counts in CAL_QUOTA.items():
        for mal, k in counts.items():
            pool = train_only.loc[(train_only["skin_str"] == tone) & (train_only["malignant"] == mal), "DDI_ID"].to_numpy()
            picked = cal_rng.choice(pool, size=k, replace=False)
            cal_ids.update(int(x) for x in picked)
    clean["is_cal45"] = clean["DDI_ID"].isin(cal_ids)
    assert int(clean["is_cal45"].sum()) == 45
    return clean


def build_cv5_splits(clean_df, seed=SEED):
    """Build 5-fold stratified splits on y x skin_tone with strictly disjoint indices."""
    strata = [f"{int(y)}_{t}" for y, t in zip(clean_df["y"], clean_df["skin_str"])]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(skf.split(clean_df, strata))


def _tta_views(img):
    w, h = img.size
    box90 = (int(round(0.05 * w)), int(round(0.05 * h)), int(round(0.95 * w)), int(round(0.95 * h)))
    return [img, ImageOps.mirror(img), ImageOps.flip(img), img.crop(box90)]



def extract(clean_df):
    import torch
    from torchvision.models import ResNet50_Weights, ViT_B_16_Weights, resnet50, vit_b_16
    ddi_ids = clean_df["DDI_ID"].to_numpy(dtype=np.int64)
    ckpt_dir = Path(torch.hub.get_dir()) / "checkpoints"
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    res_model = resnet50(weights=None)
    res_model.load_state_dict(torch.load(ckpt_dir / "resnet50-11ad3fa6.pth", map_location="cpu", weights_only=True))
    res_model.eval().to(device)
    res_tf = ResNet50_Weights.IMAGENET1K_V2.transforms()

    vit_model = vit_b_16(weights=None)
    vit_model.load_state_dict(torch.load(ckpt_dir / "vit_b_16-c867db91.pth", map_location="cpu", weights_only=True))
    vit_model.eval().to(device)
    vit_tf = ViT_B_16_Weights.IMAGENET1K_V1.transforms()

    res_raw_list, res_tta_list = [], []
    vit_raw_list, vit_tta_list = [], []
    with torch.inference_mode():
        for _, row in clean_df.iterrows():
            with Image.open(DDI_ROOT / "Files_files" / row["DDI_file"]) as src:
                img = _to_rgb(src)
            views = _tta_views(img)

            xr = torch.stack([res_tf(v) for v in views]).to(device)
            fr = res_model.avgpool(
                res_model.layer4(res_model.layer3(res_model.layer2(res_model.layer1(
                    res_model.maxpool(res_model.relu(res_model.bn1(res_model.conv1(xr))))
                ))))
            ).flatten(1).cpu().numpy()
            res_raw_list.append(fr[0])
            res_tta_list.append(fr.mean(axis=0))

            xv = torch.stack([vit_tf(v) for v in views]).to(device)
            x = vit_model._process_input(xv)
            cls_tok = vit_model.class_token.expand(x.shape[0], -1, -1)
            fv = vit_model.encoder(torch.cat([cls_tok, x], dim=1))[:, 0].cpu().numpy()
            vit_raw_list.append(fv[0])
            vit_tta_list.append(fv.mean(axis=0))

    payload = {
        "ddi_ids": ddi_ids,
        "resnet_raw": np.stack(res_raw_list).astype(np.float32),
        "resnet_tta": np.stack(res_tta_list).astype(np.float32),
        "vit_raw": np.stack(vit_raw_list).astype(np.float32),
        "vit_tta": np.stack(vit_tta_list).astype(np.float32),
    }

    return payload

def _l2_norm(arr):
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def combined_norm_vecs(emb, indices):
    vit_n = _l2_norm(emb["vit_tta"][indices].astype(np.float64))
    res_n = _l2_norm(emb["resnet_tta"][indices].astype(np.float64))
    return _l2_norm(np.concatenate([vit_n, res_n], axis=1))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(canonical(data), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def source_manifest(df):
    import torch
    import torchvision
    from PIL import __version__ as pillow_version
    weights = Path(torch.hub.get_dir()) / "checkpoints"
    hashes = {n: digest((weights/n).read_bytes()) for n in ("resnet50-11ad3fa6.pth", "vit_b_16-c867db91.pth")}
    if set(hashes.values()) != {
        "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca",
        "c867db91d3e12c6cbadabb610d73c24a546bf82d8c03a9fea34f43a712ddb0e9"}:
        raise ValueError("Unexpected vision checkpoint")
    images = {str(r.DDI_ID): digest((FILES/r.DDI_file).read_bytes()) for r in df.itertuples()}
    if len(images) != 651 or len(set(images.values())) != 651:
        raise ValueError("Duplicate ID or image")
    import inspect
    transform = [inspect.getsource(f) for f in (_to_rgb, _tta_views, extract, peri_lesional_ita_stats)]
    return dict(weights=hashes, images=images, torch=str(torch.__version__), torchvision=torchvision.__version__,
                pillow=pillow_version, preprocessing=digest(canonical(transform).encode()))


def prepare():
    df = load_clean_split()
    manifest = source_manifest(df)
    WORK.mkdir(exist_ok=True, parents=True)
    p = WORK / "features.npz"
    flag = WORK / "features.json"
    if flag.exists() and p.exists() and read_json(flag) == dict(manifest, sha=digest(p.read_bytes())):
        print("Verified frozen features", len(df))
        return
    print("Extracting frozen features", len(df), flush=True)
    payload = extract(df)
    ita = [peri_lesional_ita_stats(FILES/r.DDI_file) for r in df.itertuples()]
    payload["ita"] = np.asarray([a["ita_deg"] if a["ita_deg"] is not None else 0. for a in ita])
    payload["ita_group"] = np.asarray([a["group"] for a in ita])
    payload["valid_frac"] = np.asarray([a["valid_frac"] for a in ita])
    tmp = WORK / "features.tmp.npz"
    np.savez_compressed(tmp, **payload)
    tmp.replace(p)
    save_json(flag, dict(manifest, sha=digest(p.read_bytes())))
    print("Feature manifest", read_json(flag)["sha"])


def load_inputs():
    df = load_clean_split()
    manifest = read_json(WORK/"features.json")
    p = WORK/"features.npz"
    if manifest != dict(source_manifest(df), sha=digest(p.read_bytes())):
        raise ValueError("Feature or input provenance changed. Re-run prepare.")
    with np.load(p) as data:
        a = {k: data[k] for k in data.files}
    if not np.array_equal(a["ddi_ids"], df.DDI_ID.to_numpy()):
        raise ValueError("Image order drift")
    for k, v in a.items():
        if v.shape[0] != len(df) or (v.dtype.kind == "f" and not np.isfinite(v).all()):
            raise ValueError(f"Invalid features: {k}")
    return df, a


def inner_fold(indices, strata):
    inds = np.sort(indices)
    split = StratifiedKFold(4, shuffle=True, random_state=SEED)
    return [(inds[a], inds[b]) for a, b in split.split(inds, strata[inds])]


def design(df):
    strata = (df["y"].astype(str) + "_" + df.skin_str).to_numpy()
    outer = build_cv5_splits(df)
    outer.append((np.flatnonzero(df.split == "train"), np.flatnonzero(df.split == "test")))
    for i,(train, e) in enumerate(outer, 1):
        if i < 6:
            rest,d = train_test_split(train, test_size=80, random_state=SEED, stratify=strata[train])
        else:
            rest = np.flatnonzero((df.split == "train") & ~df.is_cal45)
            d = np.flatnonzero(df.is_cal45)
        f,c = train_test_split(rest, test_size=80, random_state=SEED, stratify=strata[rest])
        f,c,d,e = map(np.sort, (f,c,d,e))
        if not np.array_equal(np.sort(np.concatenate([f,c,d,e])), np.arange(len(df))):
            raise ValueError("F,C,D,E overlap")
        yield ("cv"+str(i) if i<6 else "test90"), f,c,d,e,inner_fold(f,strata)


if __name__ == "__main__":
    prepare()
