"""Verify all frames and speech cues before copying the local course deliverables."""
import argparse
import json
import re
import shutil
import subprocess

import cv2
import numpy as np

from demo_narration import cues
from demo_finish import FF, DELIVERY, FPS, STUDIO, digest, facts, inputs, stamp


def evaluate(folder):
    movie = folder / "film.mp4"
    live, marks, length, total = inputs(folder.name)
    timeline = json.loads((folder / "timeline.json").read_text("utf8"))
    assert timeline["recording_sha256"] == digest(live)
    frames, n = facts(movie), facts(live)
    assert frames == round(total*FPS) and n == round(length*FPS)
    start = round(timeline["recording_start"]*FPS)
    fc = (f"[0:v]trim=start_frame={start}:end_frame={start+n},settb=1/{FPS},setpts=N,crop=1920:912:0:0[a];"
          f"[1:v]settb=1/{FPS},setpts=N,crop=1920:912:0:0[b];"
          "[a][b]ssim=stats_file=frame-ssim.log:shortest=1")
    subprocess.run([FF, "-v","error","-xerror","-threads","4","-i",str(movie),"-threads","4","-i",str(live),
                    "-filter_complex",fc,"-an","-f","null","-"],cwd=folder,check=True)
    pairs = [(int(k),float(v)) for k,v in re.findall(r"n:(\d+).*?All:([0-9.]+)",
                                                     (folder/"frame-ssim.log").read_text("utf8"))]
    assert [k for k,_ in pairs] == list(range(1,n+1))
    values = np.array([v for _,v in pairs])
    assert values.min() > .975, (values.min(),values.argmin())
    report = subprocess.run([FF,"-hide_banner","-nostats","-xerror","-threads","5","-i",str(movie),
                             "-af","ebur128=peak=true:framelog=verbose","-f","null","-"],
                            capture_output=True,check=True).stderr.decode("utf8",errors="replace")
    (folder/"decode.log").write_text(report,"utf8")
    assert "Video: h264" in report and "Audio: aac" in report and "48000 Hz" in report
    loud = float(re.findall(r"I:\s+(-?[\d.]+) LUFS",report)[-1])
    peak = float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS",report)[-1])
    assert -20 < loud < -13 and peak < 0
    data = subprocess.run([FF,"-loglevel","error","-i",str(movie),"-vn","-ar","16000","-ac","1",
                           "-f","f32le","pipe:1"],capture_output=True,check=True)
    samples = np.frombuffer(data.stdout,dtype="<f4")
    assert abs(len(samples)/16000-total) < .08 and np.isfinite(samples).all()
    # Detect visible glyphs and audible speech on every caption. Exclude the two side labels.
    reader = cv2.VideoCapture(str(movie))
    prior = 0.
    captions = timeline["lines"]
    for r in captions:
        a,b = r["start"], r["end"]
        assert prior <= a < b <= total and b-a > 1
        x = samples[round(a*16000):round(b*16000)]
        assert np.sqrt(np.mean(x*x)) > .008, r["id"]
        reader.set(cv2.CAP_PROP_POS_FRAMES, int((a+b)*FPS/2))
        ok, img = reader.read()
        assert ok
        lit = np.min(img[921:,458:1462],axis=2) > 177
        assert lit.sum() > 350 and not lit[-2:].any() and not lit[:2].any(), r["id"]
        prior = b
    # At each transition, compare the recorded case label and the burned-in label against
    # adjacent reference frames; both must switch on exactly the same frame.
    aligned={}
    for name,when in timeline['cuts'].items():
        target=round(when*FPS)
        reader.set(cv2.CAP_PROP_POS_FRAMES,target-5)
        recorded=[];printed=[]
        for idx in range(11):
            ok,v=reader.read()
            assert ok
            recorded.append((v[198:236,514:636] if name!='review' else v[111:151,1700:1870]).astype(float))
            printed.append((v[945:1030,25:300] if name!='review' else v[945:1030,1560:1900]).astype(float))
        for region in (recorded,printed):
            assert np.abs(region[-1]-region[0]).mean()>1.
            change=[bool(np.abs(x-region[-1]).mean()<np.abs(x-region[0]).mean()) for x in region]
            assert change==[False]*5+[True]*6,(name,when,change)
        aligned[name]=target
    reader.release()
    visual = json.loads((folder/"trace.json").read_text("utf8"))
    counts = [len(c["events"]) for c in visual["cases"]]
    assert counts == [6,8,8] and len(captions) == len(list(cues()))
    assert [r["caption"] for r in captions] == [r["caption"] for r in cues()]
    assert [r["id"] for r in captions if "灰区" in r["caption"]][0] == "a9"
    assert not any("45%" in r["caption"] or "55%" in r["caption"] for r in captions)
    assert len({c["run"] for c in visual["cases"]}) == 1
    assert all(r["status"] == 200 for r in visual["trace"])
    assert sum(r["method"]=="POST" and r["path"].endswith("/feedback") for r in visual["trace"]) == 1
    assert len(visual["geometry"])==24
    assert visual["swaps"]==[dict(id="DDI_"+str(i),empty=True,reset=True) for i in (289,140,479)]
    assert all(r["branch"]==0 for r in visual["trace"])
    assert sum(r["path"].startswith("/course/measurement/") for r in visual["trace"])==3
    assert sum(r["path"].startswith("/course/handoff/") for r in visual["trace"])==1
    assert sum(r["method"]=="POST" and "/station" in r["path"] for r in visual["trace"])==22
    log=visual["trace"]
    onset=next(r["t"] for r in log if r["path"].startswith("/course/handoff/"))
    assert max(r["t"] for r in log if r["method"]=="POST" and "/station" in r["path"])<=onset<marks["review"]<marks["saved"]
    assert visual["receipt"]["source"]=="simulated" and visual["receipt"]["case_id"]==479
    assert all(z['events'][3]['name']=='initial_text' and z['appraisal']['external_calls']==0 for z in visual['cases'])
    assert all(z['weight']==0 for c in visual['cases'] for z in c['events'][4:-1])
    assert [c['appraisal']['reason'] for c in visual['cases']]==['neutral','low_similarity','neutral']
    assert visual['cases'][-1]['handoff']['current_response']=='invalid'
    assert visual['cases'][-1]['handoff']['source']=='local_with_verified_prior_citations'
    assert all(a["end"]<=(start/FPS)+marks[next_id]-marks["queue"] for prefix,next_id in [("a","pick140"),("b","pick479")] for a in captions if a["id"].startswith(prefix))
    assert all(word not in "".join(r["caption"] for r in captions) for word in ("校内","图文融合分支","保留模型判断","切换模型","不能说明","不代表","敏感度差距"))
    return dict(sha256=digest(movie), bytes=movie.stat().st_size, seconds=total, video="H.264",
                audio="AAC", audio_hz=48000, loudness_lufs=loud, true_peak_dbtp=peak,
                size=[1920,1080], fps=FPS, frames=frames, continuous_recording_seconds=length,
                screen_start=timeline["recording_start"], reviewed_frames=n,
                comparison_region="1920x912 excluding subtitles", minimum_ssim=round(values.min(),6),
                mean_ssim=round(values.mean(),6), cues=len(captions), max_cps=max(r["cps"] for r in captions),
                steps=counts, review="simulated", branches=[{"case":c["id"], "mode":c["mode"], "fold":c["fold"],
                "route":c["decision"], "probs":[e["p"] for e in c["events"] if e.get("p") is not None]}
                for c in visual["cases"]], source_sha256=timeline["recording_sha256"],
                remote_calls_during_recording=0, speech=timeline["voice"],
                protocol="SG4.2 · same local cv4 and guard for all three cases. 651 fixed interval retrospective CV5",
                model_preparation="20 actual initial text requests. One invalid V5 handoff. Local briefing, only three prior validated citation IDs reused.",
                handoff_failure=visual['cases'][-1]['handoff']['current_response'],
                older_selection=visual['cases'][-1]['handoff']['prior_citation_source'],
                blind_paths_sha256=digest(STUDIO.parent/"revision4"/"sealed_paths42.json"),trace_sha256=digest(folder/"trace.json"),
                results_sha256=digest(STUDIO.parent/"revision4"/"analysis.json"), same_session_batch=True,
                initial_trial_sha256=digest(STUDIO/'initial_text.json'),pilot_paths_sha256=digest(STUDIO/'normal_paths.json'),
                local_handoff_sha256=digest(STUDIO/'local_brief.json'),
                station_posts=22, feedback_writes=1, lower_third_crosses_case_change=False, verified_frame_cuts=aligned, clear_before_request=visual["swaps"])


def save(folder,report,deliver):
    lines=json.loads((folder/"timeline.json").read_text("utf8"))["lines"]
    book=["# SkinGuard 课程演示讲稿","",
      f"BME1322 人工智能课程项目 · 第五版　|　片长 {report['seconds']:.2f} 秒　|　中文配音与内嵌字幕","",
      "三例均来自第四外折，使用同一模型、检索库和分流规则。录制时本地后端执行检索、计算和状态更新，在线 LLM 使用已保存的真实回执。第三例的新交接回执校验失败，系统重新核验同一病例此前选出的三条公开资料，按本轮记录生成摘要。模拟医生的操作由脚本完成。",""]
    titles={"q1":"问题与使用者","s1":"方案与智能体闭环","a1":"病例一 · 初评结束","b1":"病例二 · 两次补查后纠正误报",
            "c1":"病例三 · 补查达上限并模拟交接","r1":"直接判断与补查结果","f1":"基线、各组准确率与局限"}
    for r in lines:
        if r["id"] in titles:book+=["## "+titles[r["id"]],""]
        book+=["**"+stamp(r["start"],True)[3:8]+"**　"+r["caption"].replace("\n",""),""]
    book+=["## 讲解依据","",
        "图像来自[经病理确认的 DDI 数据](https://pubmed.ncbi.nlm.nih.gov/35960806/)。系统用 [BiomedCLIP 的图像编码器](https://huggingface.co/microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224) 补查，外部图库来自 [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1)。","",
        "医学资料来自[美国皮肤病学会](https://www.aad.org/public/diseases/skin-cancer/squamous-cell-carcinoma)、[美国国家癌症研究所](https://www.cancer.gov/types/skin/moles-fact-sheet)和 [DermNet](https://dermnetnz.org/topics/keratoacanthoma)。[逐条来源与摘要](knowledge.md)列出全部 30 条资料。","",
        "仅供授权范围内课程展示。[实验、成本与病例核对表](evidence.md)附录给出实际调用量、分类错误与补查去向。",""]
    (folder/"video_script.md").write_text("\n".join(book),"utf8")
    from evidence import build
    build(folder,report)
    if not deliver:return
    delivery={"video.mp4":"film.mp4","video.srt":"narration.srt","video_script.md":"video_script.md",
              "video_checks.json":"checks.json","evidence.md":"evidence.md","knowledge.md":"knowledge.md","comparison.csv":"comparison.csv","handoff.md":"handoff.md","evidence.json":"evidence.json"}
    assert DELIVERY.parent.name=="submission_v5" and DELIVERY.name=="project"
    if DELIVERY.parent.exists():assert DELIVERY.parent.resolve()==DELIVERY.parent
    DELIVERY.mkdir(exist_ok=True,parents=True)
    assert DELIVERY.resolve()==DELIVERY
    ignore=DELIVERY/".gitignore"
    if not ignore.exists():ignore.write_text("# Local-only course media and verified case notes\n*\n","utf8")
    assert "*" in ignore.read_text("utf8").splitlines()
    for name,local in delivery.items():
        target=DELIVERY/name
        if target.exists() and digest(target)!=digest(folder/local):raise FileExistsError(str(target))
    for name,local in delivery.items():
        target=DELIVERY/name
        if not target.exists():
            tmp=target.with_suffix(target.suffix+".partial")
            with tmp.open("xb") as out,(folder/local).open("rb") as source:shutil.copyfileobj(source,out)
            assert digest(tmp)==digest(folder/local)
            tmp.rename(target)
        assert digest(target)==digest(folder/local)
    assert digest(DELIVERY/"video.mp4")==report["sha256"]
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--take",default="take01")
    ap.add_argument("--deliver",action="store_true")
    args=ap.parse_args()
    folder=STUDIO/args.take
    report=evaluate(folder)
    content=json.dumps(report,indent=2,ensure_ascii=False)
    print(content,flush=True)
    (folder/"checks.json").write_text(content+"\n","utf8")
    save(folder,report,args.deliver)
