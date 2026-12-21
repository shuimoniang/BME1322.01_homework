"""Align V6 33 TTS clips to recorded browser events, burn ASS subtitles, and master 1080p MP4."""
import argparse
import hashlib
import json
import re
import subprocess
import wave
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.signal import resample_poly

from lines6 import STUDIO, cues

HEAD = 17.50
ENDING = 36.80

ROOT = Path(__file__).resolve().parents[2]
FPS = 25
RATE = 48000
FF = imageio_ffmpeg.get_ffmpeg_exe()


def digest(file):
    with Path(file).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def facts(path):
    v = cv2.VideoCapture(str(path))
    assert v.isOpened(), path
    w, h, fps, frames = (v.get(i) for i in (3, 4, 5, 7))
    v.release()
    assert (w, h, fps) == (1920, 1080, FPS), (w, h, fps)
    return int(frames)


def stamp(t, sub=False):
    scale = 1000 if sub else 100
    h, n = divmod(round(t * scale), 3600 * scale)
    m, n = divmod(n, 60 * scale)
    sec, tail = divmod(n, scale)
    if sub:
        return f"{h:02d}:{m:02d}:{sec:02d},{tail:03d}"
    return f"{h}:{m:02d}:{sec:02d}.{tail:02d}"


def make_audio(path):
    with wave.open(str(path), "rb") as fp:
        assert fp.getsampwidth() == 2 and fp.getnchannels() == 1
        raw = np.frombuffer(fp.readframes(fp.getnframes()), dtype="<i2").astype(np.float64) / 32768.0
        sr = fp.getframerate()
    active = np.where(np.abs(raw) > 0.003)[0]
    assert len(active) > sr / 4, path
    raw = raw[max(0, active[0] - int(0.05 * sr)):active[-1] + int(0.09 * sr)]
    audio = resample_poly(raw, RATE, sr)
    gain = 0.110 / np.sqrt(np.mean(audio ** 2))
    audio *= min(gain, 0.944 / np.max(np.abs(audio)))
    n = 144
    audio[:n] *= np.linspace(0, 1, n)
    audio[-n:] *= np.linspace(1, 0, n)
    return audio


def cue_schedule(marks):
    q0 = marks["queue"]
    schedule = {
        # Intro
        "open": 0.20,
        "aim": 5.45,
        "flow": 11.60,
        # Live queue + Case 0 (DDI_315)
        "queue": HEAD + 0.15,
        "models": HEAD + (marks["open_0"] - q0) + 0.10,
        "tone": HEAD + (marks["measure_0"] - q0) + 0.10,
        "weight": HEAD + (marks["measure_0"] - q0) + 4.75,
        "refs": HEAD + (marks["first_0"] - q0) + 0.10,
        "gap": HEAD + (marks["first_0"] - q0) + 4.95,
        "guide": HEAD + (marks["knowledge_0"] - q0) + 0.10,
        "text": HEAD + (marks["knowledge_0"] - q0) + 5.70,
        "mix": HEAD + (marks["combine_0"] - q0) + 0.10,
        "score": HEAD + (marks["combine_0"] - q0) + 6.80,
        "band": HEAD + (marks["combine_0"] - q0) + 10.95,
        "direct": HEAD + (marks["done_0"] - q0) + 0.15,
        # Case 1 (DDI_140)
        "second": HEAD + (marks["pick_1"] - q0) + 0.20,
        "s0": HEAD + (marks["combine_1"] - q0) + 0.12,
        "s1": HEAD + (marks["extra_1_2"] - q0) + 0.12,
        "s2": HEAD + (marks["extra_1_3"] - q0) + 0.12,
        "exit": HEAD + (marks["done_1"] - q0) + 0.15,
        # Case 2 (DDI_479)
        "third": HEAD + (marks["pick_2"] - q0) + 0.20,
        "t1": HEAD + (marks["extra_2_2"] - q0) + 0.12,
        "t2": HEAD + (marks["extra_2_3"] - q0) + 0.12,
        "handoff": HEAD + (marks["brief_2"] - q0) + 0.15,
        "review": HEAD + (marks["review_2"] - q0) + 0.15,
        "reason": HEAD + (marks["written"] - q0) + 0.15,
        "saved": HEAD + (marks["saved_2"] - q0) + 0.12,
    }
    return schedule


def build_timeline(take, voice):
    folder = STUDIO / take
    live = folder / "live.webm"
    trace = json.loads((folder / "trace.json").read_text("utf8"))
    assert not trace["errors"], trace["errors"]
    marks = trace["markers"]
    live_time = facts(live) / FPS
    assert live_time >= 30.0, f"Continuous live run too short: {live_time}s"
    total = round((HEAD + live_time + ENDING) * FPS) / FPS
    if total > 180.0:
        raise RuntimeError(f"Total video duration {total:.2f}s exceeds 180s limit!")

    outro_base = HEAD + live_time
    sched = cue_schedule(marks)
    sched.update({
        "total": outro_base + 0.20,
        "matrix": outro_base + 6.00,
        "retried": outro_base + 10.85,
        "delta": outro_base + 17.85,
        "compare": outro_base + 23.45,
        "limit": outro_base + 30.25,
    })

    seq = list(cues())
    for row in seq:
        row["start"] = round(sched[row["id"]], 2)

    track = np.zeros(round(total * RATE), dtype=np.float64)
    for n, row in enumerate(seq):
        stop = seq[n + 1]["start"] if n + 1 < len(seq) else total - 0.12
        span = stop - row["start"]
        assert span > 0.8, (row["id"], row["start"], stop)
        sound = make_audio(STUDIO / f"voice_{voice}" / f"{row['id']}.wav")
        dur = len(sound) / RATE
        if dur > span - 0.10:
            factor = dur / (span - 0.16)
            if factor > 1.25:
                raise ValueError((row["id"], "TTS too long for span", dur, span, factor))
            b = subprocess.run(
                [FF, "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "1",
                 "-i", "pipe:0", "-af", f"atempo={factor:.6f}", "-f", "f32le", "pipe:1"],
                input=sound.astype("<f4").tobytes(), capture_output=True, check=True,
            )
            sound = np.frombuffer(b.stdout, dtype="<f4")
        st_idx = round(row["start"] * RATE)
        track[st_idx:st_idx + len(sound)] = sound
        row["voice_seconds"] = round(len(sound) / RATE, 3)
        vchars = len(re.sub(r"\s+", "", row["caption"]))
        row["end"] = round(min(stop - 0.06, row["start"] + max(row["voice_seconds"] + 0.30, 1.80)), 2)
        row["cps"] = round(vchars / max(0.5, row["end"] - row["start"]), 2)

    return folder, live, seq, track, live_time, total, marks


def build_ass_srt(seq, marks, live_time):
    q0 = marks["queue"]
    t_c1 = HEAD + (marks["pick_1"] - q0)
    t_c2 = HEAD + (marks["pick_2"] - q0)
    t_rev = HEAD + (marks["review_2"] - q0)
    t_end = HEAD + live_time
    ass = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
YCbCr Matrix: TV.709
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Speech,Microsoft YaHei,46,&H00F8FAFF,&H00FFFFFF,&H00140805,&H90000000,-1,0,0,0,100,100,0.8,0,1,1.1,0,2,55,55,5,1
Style: Label,Microsoft YaHei,25,&H00C6E76C,&H00FFFFFF,&H00140805,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
Style: Note,Microsoft YaHei,23,&H00DBCABB,&H00FFFFFF,&H00140805,&H00000000,0,0,0,0,100,100,0,0,1,0,0,6,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    segments = [
        (HEAD, t_c1, "01  病例一 (DDI_315)", "工作台实录  /  初评明确良性"),
        (t_c1, t_c2, "02  病例二 (DDI_140)", "工作台实录  /  两轮补查纠正误报"),
        (t_c2, t_rev, "03  病例三 (DDI_479)", "工作台实录  /  低置信上限转交"),
        (t_rev, t_end, "03  病例三 (DDI_479)", "工作台实录  /  模拟医生复核 v2"),
    ]
    for begin, finish, name, note in segments:
        ass += f"Dialogue: 1,{stamp(begin)},{stamp(finish)},Label,,0,0,0,,{{\\pos(44,987)}}{name}\n"
        ass += f"Dialogue: 1,{stamp(begin)},{stamp(finish)},Note,,0,0,0,,{{\\pos(1876,987)}}{note}\n"

    srt = []
    for i, row in enumerate(seq, 1):
        srt.append(f"{i}\n{stamp(row['start'], True)} --> {stamp(row['end'], True)}\n{row['caption']}\n\n")
        line = row["caption"].replace("\n", r"\N")
        ass += f"Dialogue: 2,{stamp(row['start'])},{stamp(row['end'])},Speech,,0,0,0,,{{\\an5\\pos(960,987)}}{line}\n"
    return ass, "".join(srt)


def finish(take, voice):
    folder, live, seq, track, live_time, total, marks = build_timeline(take, voice)
    with wave.open(str(folder / "narration.wav"), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes((np.clip(track, -0.99, 0.99) * 32767).astype("<i2").tobytes())

    ass, srt = build_ass_srt(seq, marks, live_time)
    (folder / "captions.ass").write_text(ass, encoding="utf-8-sig")
    (folder / "narration.srt").write_text(srt, encoding="utf-8-sig")
    (folder / "timeline.json").write_text(json.dumps(dict(
        voice=voice,
        lines=seq,
        seconds=total,
        recording_seconds=live_time,
        recording_start=HEAD,
        recording_sha256=digest(live),
    ), ensure_ascii=False, indent=2), "utf8")

    intro = STUDIO / "graphics" / "intro.mp4"
    outro = STUDIO / "graphics" / "outro.mp4"
    assert facts(intro) == round(HEAD * FPS) and facts(outro) == round(ENDING * FPS)

    filters = "".join(f"[{i}:v]setpts=PTS-STARTPTS,setsar=1,format=yuv420p[f{i}];" for i in range(3))
    filters += "[f0][f1][f2]concat=n=3:v=1:a=0,ass=captions.ass[v];"
    filters += "[3:a]loudnorm=I=-16:LRA=7:TP=-1.7,aresample=48000[a]"
    videofile = folder / "film.mp4"
    cmd = [
        FF, "-y", "-hide_banner", "-i", str(intro), "-i", str(live), "-i", str(outro), "-i", "narration.wav",
        "-filter_complex", filters, "-map", "[v]", "-map", "[a]", "-map_metadata", "-1",
        "-c:v", "libx264", "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", "25", "-preset", "medium",
        "-crf", "16", "-threads", "6", "-g", "50", "-maxrate", "12M", "-bufsize", "24M",
        "-c:a", "aac", "-ar", "48000", "-b:a", "160k", "-movflags", "+faststart",
        "-metadata", "title=SkinGuard V6 | BME1322 Final Project", "-metadata:s:a:0", "language=zho",
        "-t", f"{total:.2f}", str(videofile),
    ]
    with (folder / "master.log").open("wb") as fp:
        subprocess.run(cmd, cwd=folder, stdout=fp, stderr=fp, check=True)
    assert facts(videofile) == round(total * FPS)
    print(f"Mastered {videofile} ({total:.2f}s total, {live_time:.2f}s continuous live)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--take", default="take01")
    ap.add_argument("--voice", default="Melo")
    args = ap.parse_args()
    finish(args.take, args.voice)
