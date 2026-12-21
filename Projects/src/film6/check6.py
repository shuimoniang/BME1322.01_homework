"""Verify V6 mastered video specs, live SQLite trace, audio/captions, and stage submission_v6/project."""
import argparse
import hashlib
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / ".runtime" / "video" / "revision6"
SCAN = ROOT / ".runtime" / "experiments" / "p0_neighbor_scan_20261217"
DELIVERY = ROOT / "submission_v6" / "project"
FF = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 25


def digest(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def check_and_deliver(take, deliver):
    folder = STUDIO / take
    movie = folder / "film.mp4"
    timeline = json.loads((folder / "timeline.json").read_text("utf8"))
    trace = json.loads((folder / "trace.json").read_text("utf8"))
    assert not trace["errors"], trace["errors"]

    cap = cv2.VideoCapture(str(movie))
    assert cap.isOpened()
    w, h, fps, frames = (cap.get(i) for i in (3, 4, 5, 7))
    cap.release()
    assert (int(w), int(h), fps) == (1920, 1080, FPS)
    total_sec = frames / FPS
    live_sec = timeline["recording_seconds"]
    assert 30.0 <= live_sec <= total_sec <= 180.0, (live_sec, total_sec)

    probe = subprocess.run(
        [FF, "-hide_banner", "-i", str(movie)],
        capture_output=True, text=True, encoding="utf8", errors="replace",
    ).stderr
    assert "Video: h264" in probe and "Audio: aac" in probe and "48000 Hz" in probe

    con = sqlite3.connect(folder / "station6.sqlite")
    reports = con.execute("select session, version, data from reports order by session, version").fetchall()
    traces = con.execute("select count(*) from trace").fetchone()[0]
    con.close()
    v1_count = sum(1 for _, ver, _ in reports if ver == 1)
    v2_count = sum(1 for _, ver, _ in reports if ver == 2)
    assert v1_count == 3 and v2_count == 1 and traces >= 20, (v1_count, v2_count, traces)

    # Extract 3 key frames for visual inspection
    cap = cv2.VideoCapture(str(movie))
    for tag, sec in [("frame_intro", 5.0), ("frame_live", timeline["recording_seconds"] * 0.45 + timeline["recording_start"]), ("frame_outro", total_sec - 12.0)]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * FPS))
        ok, img = cap.read()
        if ok:
            cv2.imwrite(str(folder / f"{tag}.png"), img)
    cap.release()

    lines = timeline["lines"]
    script_md = [
        "# SkinGuard V6 课程演示讲稿",
        "",
        f"BME1322 人工智能课程项目 · 第六版 | 片长 {total_sec:.2f} 秒 | 连续实录 {live_sec:.2f} 秒",
        "",
    ] + [f"- **{r['start']:.2f}s** `{r['id']}`: {r['caption'].replace(chr(10), ' ')}" for r in lines]
    (folder / "video_script.md").write_text("\n".join(script_md) + "\n", encoding="utf8")

    checks = {
        "sha256": digest(movie),
        "bytes": movie.stat().st_size,
        "resolution": [1920, 1080],
        "fps": FPS,
        "total_seconds": round(total_sec, 2),
        "continuous_live_seconds": round(live_sec, 2),
        "cues": len(lines),
        "sqlite_v1_reports": v1_count,
        "sqlite_v2_reports": v2_count,
        "sqlite_trace_rows": traces,
        "errors": trace["errors"],
    }
    (folder / "checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    print(json.dumps(checks, indent=2, ensure_ascii=False), flush=True)

    if deliver:
        DELIVERY.mkdir(parents=True, exist_ok=True)
        (DELIVERY / ".gitignore").write_text("# Local-only V6 course media and verified artifacts\n*\n", encoding="utf8")
        copies = {
            "video.mp4": movie,
            "video.srt": folder / "narration.srt",
            "video_script.md": folder / "video_script.md",
            "video_checks.json": folder / "checks.json",
            "workflow.pdf": SCAN / "diagram_v6" / "method_v6.pdf",
        }
        for name, src in copies.items():
            shutil.copy2(src, DELIVERY / name)
        print("Delivered V6 package to", DELIVERY, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", default="take01")
    ap.add_argument("--deliver", action="store_true")
    args = ap.parse_args()
    check_and_deliver(args.take, args.deliver)
