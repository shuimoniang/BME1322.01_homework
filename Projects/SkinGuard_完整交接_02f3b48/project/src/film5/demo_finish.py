"""Align local narration to browser events, burn captions, and master a single 1080p MP4."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import wave

import cv2
import imageio_ffmpeg
import numpy as np
from scipy.signal import resample_poly

from demo_narration import STUDIO, cues, HEAD, ENDING

ROOT = Path(__file__).resolve().parents[2]
DELIVERY = ROOT / "submission_v5" / "project"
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
    assert (w, h, fps) == (1920, 1080, FPS)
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
        raw = np.frombuffer(fp.readframes(fp.getnframes()), dtype="<i2").astype(np.float64) / 32768.
        sr = fp.getframerate()
    active = np.where(np.abs(raw) > .003)[0]
    assert len(active) > sr / 4, path
    raw = raw[max(0, active[0] - int(.06*sr)):active[-1] + int(.1*sr)]
    audio = resample_poly(raw, RATE, sr)
    # Level the spoken portion of each line, leaving brief pauses between sentences.
    gain = .110 / np.sqrt(np.mean(audio**2))
    audio *= min(gain, .944 / np.max(np.abs(audio)))
    n = 144
    audio[:n] *= np.linspace(0,1,n)
    audio[-n:] *= np.linspace(1,0,n)
    return audio


def frame_markers(live,elapsed):
    # Playwright may begin encoding a few tenths of a second after the first queue event.
    # Measure the encoding offset on three independent state changes before aligning speech.
    source=cv2.VideoCapture(str(live));offsets=[]
    for name in ('pick140','pick479','review'):
        center=round((elapsed[name]-elapsed['queue'])*FPS)
        source.set(cv2.CAP_PROP_POS_FRAMES,center-19)
        sample=[]
        for _ in range(39):
            ok,img=source.read()
            assert ok
            rect=img[198:236,514:636] if name!='review' else img[111:151,1700:1870]
            sample.append(rect.astype(float))
        dist=np.asarray([np.abs(a-b).mean() for a,b in zip(sample,sample[1:])])
        assert max(dist)>12
        offsets.append(int(np.argmax(dist))+1-19)
    source.release()
    assert max(offsets)-min(offsets)<=2 and max(abs(k) for k in offsets)<=16,offsets
    shift=float(np.median(offsets))/FPS
    return {k:v if k=='queue' else v+shift for k,v in elapsed.items()}


def inputs(take):
    live = STUDIO / take / "live.webm"
    trace = json.loads((live.parent / "trace.json").read_text("utf8"))
    legacy=STUDIO.parent/'revision4'
    verified=json.loads((legacy/'analysis.json').read_text('utf8'))
    assert not trace["probe"] and not trace["errors"] and trace["review"]=="simulated"
    assert [c["id"] for c in trace["cases"]]==[289,140,479]
    assert len({c["run"] for c in trace["cases"]})==1
    assert trace["receipt"]["case_id"]==479 and trace["receipt"]["source"]=="simulated"
    assert trace["receipt"]["verdict"]=="benign" and trace["receipt"]["issue"]=="score"
    assert all(g["y"]<=918 and g["width"]<=g["box"]+1 for g in trace["geometry"])
    assert verified["sealed"]==digest(legacy/"sealed_paths42.json")=="39ccadbb1b01b01e9e46bfad6518eb54352d6f542717b603ec99319a00da2240"
    assert digest(legacy/"analysis.json")=="70ad4e4465bef8606ffdf2b459baa0d6a3a018317d1635fd3fcb169c06db0c3e"
    root=digest(STUDIO/'normal_paths.json')
    assert root=='514377142887d3ad977cf4f22fd2b050e770f1598b32aa844730ee16a3d962ca'
    paths={z['id']:z for z in json.loads((STUDIO/'normal_paths.json').read_bytes())['rows']}
    for case in trace["cases"]:
        ex=paths[case["id"]]
        assert case["width"]==.15 and case["mode"]=="local" and case["fold"]=="cv4"
        assert case["run"]==root and case["decision"]==ex["route"] and case['fold']==ex['fold']
        assert all(e["status"]=="done" for e in case["events"]) and case["events"][2]["source"]=="local_only"
        assert case['events'][3]['name']=='initial_text' and case['appraisal']['source']=='stored_initial_text'
        assert all(case['appraisal'][k]==v for k,v in ex['initial_review'].items())
        assert case['events'][3]['cards']==ex['initial_review']['documents']
        rounds=case["events"][4:-1]
        assert [e["p"] for e in rounds]==[h["p"] for h in ex["history"]]
        assert [e["positive"] for e in rounds]==[h["positive"] for h in ex["history"]]
        assert [e["gray"] for e in rounds]==[.35<=e["p"]<=.65 for e in rounds]
        assert [j for e in case["events"] for j in (e.get("refs") or [])]==sum([j["refs"] for j in ex["history"]],[])
        assert all(x["knowledge"]=="local_medical_index" and x['weight']==h['weight'] and x['guard']==h['guard'] for x,h in zip(rounds[1:],ex['history'][1:],strict=True))
        if case["request"]:
            assert case["id"]==479 and case["handoff"]["source"]=="local_with_verified_prior_citations"
            assert case["handoff"]["current_response"]=='invalid' and case['handoff']['guard']=='neutral'
            assert case["handoff"]["receipt_run"]==case["run"] and not case["handoff"]["external_calls"]
        else:assert case["handoff"] is None
    posts = [r["path"] for r in trace["trace"] if r["method"] == "POST"]
    assert all(r["status"] == 200 for r in trace["trace"] if r["method"] == "POST")
    assert posts == [path for n in (5,7,7) for path in (
        ["/api/phase10/agent/station"] + ["/api/phase10/agent/station/session/next"]*n
    )] + ["/api/phase10/agent/feedback"]
    elapsed = trace["markers"]
    live_time = facts(live) / FPS
    assert live_time >= 30 and abs(elapsed["out"] - elapsed["queue"] - live_time) < 1
    length = round((HEAD + live_time + ENDING)*FPS) / FPS
    if length > 180:
        raise RuntimeError("Over the 180-second limit. Re-time narration before changing the take.")
    assert [c["decision"] for c in trace["cases"]] == ["outside_band", "exit", "cap"]
    assert verified["stats"]["local"]["cap"]["n"]==51
    return live, frame_markers(live,elapsed), live_time, length


def timed(take, voice):
    live, marks, length, total = inputs(take)
    seq = list(cues())
    for r in seq:
        if r["part"] == "live":
            at = HEAD + marks[r["anchor"]] - marks["queue"] + r["offset"]
        else:
            at = (HEAD+length if r["part"]=="outro" else 0.) + r["anchor"]
        r["start"] = round(at, 2)
    track = np.zeros(round(total * RATE), dtype=np.float64)
    for n, row in enumerate(seq):
        stop = seq[n+1]["start"] if n+1 < len(seq) else total-.16
        span = stop - row["start"]
        path = STUDIO / ("voice_" + voice) / (row["id"] + ".wav")
        sound = make_audio(path)
        if len(sound) / RATE > span-.15:
            factor = (len(sound)/RATE)/(span-.22)
            if factor > 1.22:
                raise ValueError((row["id"],"TTS clip is too long, shorten the line",factor))
            b = subprocess.run([FF, "-hide_banner","-loglevel","error","-f","f32le","-ar",str(RATE),"-ac","1",
                                "-i","pipe:0","-af",f"atempo={factor:.6f}","-f","f32le","pipe:1"],
                               input=sound.astype("<f4").tobytes(),capture_output=True,check=True)
            sound = np.frombuffer(b.stdout, dtype="<f4")
        start = round(row["start"]*RATE)
        assert start >= 0 and len(sound)/RATE < span-.09
        track[start:start+len(sound)] = sound
        row["voice_seconds"] = round(len(sound) / RATE,3)
        vchars = len(re.sub(r"\s+", "", row["caption"]))
        duration = min(span-.09, max(len(sound)/RATE+.36, vchars/5, 2.15))
        row["end"] = round(row["start"]+duration,2)
        row["cps"] = round(vchars/duration, 2)
        assert row["cps"] <= 6 and len(row["caption"].splitlines()) <= 2, row
        assert max(len(line.replace(" ","")) for line in row["caption"].splitlines()) <= 16, row
    for prefix,next_id in [('a','140'),('b','479')]:
        change=HEAD+marks["pick"+next_id]-marks["queue"]
        tail=[z for z in seq if z['id'].startswith(prefix)][-1]
        assert tail['start']+tail['voice_seconds']<=change
        tail['end']=min(tail['end'],round(change-.04,2))
    return live, seq, track, length, total


def visible_cuts(live,marks):
    # The pointer event precedes the first recorded frame of the new record.
    # Measure the change in displayed case number and operator tag on the live track.
    stream=cv2.VideoCapture(str(live))
    result={}
    for name in ('pick140','pick479','review'):
        center=round((marks[name]-marks['queue'])*FPS)
        stream.set(cv2.CAP_PROP_POS_FRAMES,center-8)
        frames=[]
        for i in range(25):
            ok,frame=stream.read()
            assert ok
            part=frame[198:236,514:636] if name!='review' else frame[111:151,1700:1870]
            frames.append(part.astype(float))
        assert np.abs(frames[0]-frames[-1]).mean()>12
        newer=[np.abs(x-frames[-1]).mean()<np.abs(x-frames[0]).mean() for x in frames]
        assert newer==sorted(newer)
        cut=(center-8+newer.index(True))/FPS
        assert abs(cut-marks[name]+marks['queue'])<.4
        result[name]=round(HEAD+cut,2)
    stream.release()
    return result


def captions(seq, length, cuts):
    ass = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
YCbCr Matrix: TV.709
ScaledBorderAndShadow: yes
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Speech,Microsoft YaHei,48,&H00F8FAFF,&H00FFFFFF,&H00140805,&H90000000,-1,0,0,0,100,100,0.8,0,1,1.1,0,2,55,55,5,1
Style: Label,Microsoft YaHei,26,&H00C6E76C,&H00FFFFFF,&H00140805,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,4,0,0,0,1
Style: Note,Microsoft YaHei,24,&H00DBCABB,&H00FFFFFF,&H00140805,&H00000000,0,0,0,0,100,100,0,0,1,0,0,6,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    # The video layer stays full size. These overlays sit entirely in the reserved bottom strip.
    # libass uses a millisecond time base. Put transitions between frames, never exactly at PTS.
    at = lambda m: cuts[m]-.5/FPS
    segments = [(HEAD, at("pick140"), "01     DDI_289", "工作台实录   /   自动执行"),
                (at("pick140"), at("pick479"), "02     DDI_140", "工作台实录   /   自动执行"),
                (at("pick479"), at("review"), "03     DDI_479", "工作台实录   /   自动执行"),
                (at("review"), HEAD+length, "03     DDI_479", "工作台实录   /   模拟复核")]
    for begin, finish, name, note in segments:
        for style, place, label in (("Label","44,987",name),("Note","1876,987",note)):
            ass += f"Dialogue: 1,{stamp(begin)},{stamp(finish)},{style},,0,0,0,,{{\\pos({place})}}{label}\n"
    srt = []
    for i, row in enumerate(seq, 1):
        start, end, caption = row["start"],row["end"],row["caption"]
        srt.append(f"{i}\n{stamp(start,True)} --> {stamp(end,True)}\n{caption}\n\n")
        line = caption.replace("\n",r"\N")
        coord = r"{\an5\pos(960,987)}"
        ass += f"Dialogue: 2,{stamp(start)},{stamp(end)},Speech,,0,0,0,,{coord}{line}\n"
    return ass, "".join(srt)


def prepare(take, voice):
    live, seq, track, length, total = timed(take,voice)
    folder = STUDIO / take
    with wave.open(str(folder / "narration.wav"),"wb") as out:
        out.setparams((1,2,RATE,0,"NONE","not compressed"))
        out.writeframes((np.clip(track,-.99,.99)*32767).astype("<i2").tobytes())
    marks = json.loads((folder/"trace.json").read_text("utf8"))["markers"]
    marks=frame_markers(live,marks)
    cuts=visible_cuts(live,marks)
    ass, srt = captions(seq,length,cuts)
    (folder/"captions.ass").write_text(ass,encoding="utf-8-sig")
    (folder/"narration.srt").write_text(srt,encoding="utf-8-sig")
    (folder/"timeline.json").write_text(json.dumps(dict(voice=voice,lines=seq,seconds=total,cuts=cuts,
        recording_seconds=length,recording_start=HEAD,recording_sha256=digest(live)),ensure_ascii=False,indent=2),"utf8")
    print("seconds",total,"continuous",length,"captions",len(seq),"max cps",max(q["cps"] for q in seq),flush=True)
    return folder, live, total


def finish(take, voice, prepare_only):
    folder, live, total = prepare(take,voice)
    if prepare_only:
        return
    intro = STUDIO / "graphics/intro.mp4"
    outro = STUDIO / "graphics/outro.mp4"
    assert facts(intro) == round(HEAD*FPS) and facts(outro) == round(ENDING*FPS)
    filters = "".join(f"[{i}:v]setpts=PTS-STARTPTS,setsar=1,format=yuv420p[f{i}];" for i in range(3))
    filters += "[f0][f1][f2]concat=n=3:v=1:a=0,ass=captions.ass[v];"
    filters += "[3:a]loudnorm=I=-16:LRA=7:TP=-1.7,aresample=48000[a]"
    videofile = folder / "film.mp4"
    cmd = [FF, "-y","-hide_banner","-i",str(intro),"-i",str(live),"-i",str(outro),"-i","narration.wav",
           "-filter_complex",filters,"-map","[v]","-map","[a]","-map_metadata","-1",
           "-c:v","libx264","-profile:v","high","-pix_fmt","yuv420p","-r","25","-preset","medium",
           "-crf","15","-threads","6","-g","50","-maxrate","12M","-bufsize","24M",
           "-c:a","aac","-ar","48000","-b:a","160k","-movflags","+faststart",
           "-metadata","title=SkinGuard | BME1322 Final Project", "-metadata:s:a:0","language=zho",
           "-t",f"{total:.2f}",str(videofile)]
    with (folder / "master.log").open("wb") as fp:
        subprocess.run(cmd,cwd=folder,stdout=fp,stderr=fp,check=True)
    assert facts(videofile) == round(total*FPS)
    print("Candidate", videofile.name, videofile.stat().st_size, digest(videofile))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--take", default="take01")
    p.add_argument("--voice", choices=("Melo","Huihui","Yaoyao","Kangkang"),default="Melo")
    p.add_argument("--prepare", action="store_true")
    args = p.parse_args()
    finish(args.take,args.voice,args.prepare)
