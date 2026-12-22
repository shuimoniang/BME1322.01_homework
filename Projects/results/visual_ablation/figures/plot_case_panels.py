"""Build a private illustrated report from authorized DDI and PAD-UFES-20 files.

python results/visual_ablation/figures/plot_case_panels.py <directory containing ddi_data and PAD-UFES-20>
Outputs report.local.md and two local-only PNGs. Do not redistribute these files.
"""
import argparse
import csv
import hashlib
import io
import re
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from paper_style import INK, BLUE, GREEN, AMBER, TITLE, BODY

PROJECT = Path(__file__).resolve().parents[3]
# One digest per ordered panel (target, then mal1, ben1, mal2, ben2 per round).
PANELS = {
    140: ("acrochordon", "皮赘", "76c15b925a3c75bf9589bd077d108a092784d0c03ce61096f51c0f1d7953f764"),
    479: ("epidermal-cyst", "表皮样囊肿", "9c9181e99fafecb0eda2a2e71533ff1a0528c6de4acac2ffac34598ae00943b9"),
}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def pad_index(base, ddi):
    # Match the archived bank's lesion selection and original ZIP member order.
    used, selected, entries = set(), {}, []
    for r in sorted(read_rows(base/"metadata.csv"), key=lambda r: r["img_id"]):
        group = r["patient_id"], r["lesion_id"]
        label = r["diagnostic"]
        if group not in used and label in {"MEL", "SCC", "BCC", "NEV", "SEK"}:
            used.add(group)
            selected[r["img_id"]] = label in {"MEL", "SCC", "BCC"}
    known = {hashlib.sha256(path.read_bytes()).digest() for path, _, _ in ddi.values()}
    for k in (1, 2, 3):
        archive = base/"images"/f"imgs_part_{k}.zip"
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                name = Path(member).name
                if not member.startswith("__MACOSX/") and name in selected:
                    label = selected.pop(name)
                    digest = hashlib.sha256(z.read(member)).digest()
                    if digest not in known:
                        known.add(digest)
                        entries.append((archive, member, label))
    if selected or len(entries) != 1240:
        raise ValueError("PAD reference order requires the original 1,240-image bank")
    return entries


def load_panel(case, rows, ddi, pad):
    if [r["round"] for r in rows] != ["0", "1", "2"] or ddi[case][2] != PANELS[case][0]:
        raise ValueError(f"Unexpected stage or target diagnosis for {case}")
    hashes = []

    def photo(source, idx, positive):
        if source == "DDI":
            path, label, _ = ddi[idx]
            raw = path.read_bytes()
        elif source == "PAD":
            archive, member, label = pad[idx]
            with zipfile.ZipFile(archive) as z:
                raw = z.read(member)
        else:
            raise ValueError(source)
        if label != positive:
            raise ValueError(f"Label mismatch: {source} {idx}")
        hashes.append(hashlib.sha256(raw).hexdigest())
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")

    target = photo("DDI", case, False)
    stages = []
    for row in rows:
        refs = []
        for key in ("mal1", "ben1", "mal2", "ben2"):
            idx, sim = re.fullmatch(r"(\d+) \(([\d.]+)\)", row[key]).groups()
            refs.append((photo(row["source"], int(idx), key.startswith("mal")), idx, sim))
        stages.append([refs[i] for i in (0, 2, 1, 3)])
    if hashlib.sha256("".join(hashes).encode()).hexdigest() != PANELS[case][2]:
        raise ValueError(f"Images differ from the archived retrieval order for {case}")
    return target, stages


def draw(case, target, stages):
    fig = plt.figure(figsize=(14, 6.85))
    def label(x, y, text, ink=INK, size=BODY):
        fig.text(x, y, text, fontsize=size, color=ink, ha="center", va="center", weight="bold")

    def image_at(pic, x, y, w, h):
        ax = fig.add_axes((x-w/2, y-h/2, w, h))
        ax.imshow(pic, interpolation="antialiased", aspect="equal")
        ax.set_axis_off()

    label(.166, .95, "目标图像", size=TITLE)
    image_at(target, .166, .51, .308, .715)
    label(.166, .101, "病理真值  ·  良性" + "（" + PANELS[case][1] + "）", GREEN)
    label(.544, .95, "恶性参照", AMBER, TITLE)
    label(.844, .95, "良性参照", GREEN, TITLE)
    for i, refs in enumerate(stages):
        y = .785 - i*.30
        label(.371, y+.018, ("初评", "补查一", "补查二")[i])
        label(.371, y-.044, ("DDI", "DDI", "PAD")[i], BLUE)
        for x, (pic, idx, sim) in zip((.474, .614, .774, .914), refs):
            image_at(pic, x, y, .133, .224)
            label(x, y-.143, f"{idx}  ·  {sim}")
    fig.savefig(PROJECT/"figures"/f"case_{case}_panel.png", dpi=300)
    plt.close(fig)


def main(root):
    base = root/"ddi_data"
    ddi = {int(r["DDI_ID"]): (base/"Files_files"/r["DDI_file"], r["malignant"].lower()=="true", r["disease"])
           for r in read_rows(base/"ddi_metadata.csv")}
    pad = pad_index(root/"PAD-UFES-20", ddi)
    rows = read_rows(PROJECT/"results"/"case_trajectories.csv")
    report = (PROJECT/"report.md").read_text(encoding="utf8")
    for case in PANELS:
        draw(case, *load_panel(case, [r for r in rows if int(r["case"]) == case], ddi, pad))
        link = f"![目标图及各轮新增参照，图下为参照编号和余弦相似度](figures/case_{case}_panel.png)"
        title = rf"^#### DDI_{case}\s+[^\n]+$"
        report, count = re.subn(title, lambda m: m.group() + "\n\n" + link, report, flags=re.M)
        if count != 1:
            raise ValueError(f"Expected one case heading for {case}")
    (PROJECT/"report.local.md").write_text(report, encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_root", type=Path)
    main(parser.parse_args().data_root)
