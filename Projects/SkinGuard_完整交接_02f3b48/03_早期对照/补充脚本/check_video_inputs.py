"""Read-only, offline inventory for the two 2026-12-17 video production paths. Run with medsam2."""
from pathlib import Path
import argparse, hashlib, subprocess, json, sys, os, shutil
ROOT = Path(__file__).resolve().parents[1]
V = ROOT / ".runtime/video/revision5"
V4 = V.parent / "revision4"
P = ROOT / ".runtime/phase11"
MEDIA = ROOT / ".runtime/experiments/p0_neighbor_scan_20261217/media"
T = ROOT / "scripts/film5"
parser = argparse.ArgumentParser()
parser.add_argument("--browser", default=r"E:\anaconda\envs\try\python.exe")
parser.add_argument("--mode", choices=["course","photo"], default="course")
args = parser.parse_args()
issues = []
def require(p, sha=None):
    if not p.is_file() or not p.stat().st_size:
        issues.append(f"missing or empty: {p}")
        return
    if sha:
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest() != sha:
                issues.append("hash mismatch: " + p.name)
def check(s, command):
    r = subprocess.run(command, capture_output=True, text=True, errors="replace")
    if r.returncode:
        issues.append(s+" unavailable: "+(r.stderr.splitlines() or [str(r.returncode)])[-1][:190])
    else: print(s,r.stdout.strip())
for file,sha in [
    (V/"normal_paths.json","514377142887d3ad977cf4f22fd2b050e770f1598b32aa844730ee16a3d962ca"),
    (V/"initial_text.json","359a61a53254eddb395dc12643e0bed1a87acd82a31b5c932b4e89b6e34bc1f1"),
    (V4/"visual_bound.json","1cf978d749edefb95e7a05757ddebfc56b49d49ea1cee153670772737f6681a7"),
    (V4/"sealed_paths42.json","39ccadbb1b01b01e9e46bfad6518eb54352d6f542717b603ec99319a00da2240"),
    (V4/"analysis.json","70ad4e4465bef8606ffdf2b459baa0d6a3a018317d1635fd3fcb169c06db0c3e")]:
    require(file,sha)
for folder,names in [
    (T,"service.py run.js screen.html desk.css record.py verify5.py demo_narration.py demo_finish.py demo_check.py demo_graphics.py"),
    (ROOT/"scripts/film4","clinical.json evidence4.py guard42.py upgrade.py observations.py"),
    (ROOT/"web","mark.svg"), (P,"features.json features.npz"),(P/"local/cv4","archive.json"),
    (V4,"ddi_bio.json ddi_bio.npz pad_bio.json pad_bio.npz optical.json guard42.json joined_eval.json text_receipts.sqlite"),
    (V,"requests.sqlite initial_requests.json local_brief.json summary_manifest.json briefing_manifest.json"),
    (V if args.mode=="photo" else MEDIA,"graphics/intro.mp4 graphics/outro.mp4")]:
    for n in names.split(): require(folder/n)
if args.mode=="course":
    for n in "course_record.py course_finish.py course_cards.js course_graphics.py".split(): require(MEDIA/n)
else:
    for k in (1,2,3):
        require(Path(os.environ.get("SKINGUARD_DDI_ROOT",r"D:\大三上\医学统计与数据分析\project\ddi_data")).parent/
                "PAD-UFES-20/images"/f"imgs_part_{k}.zip")
ddi=Path(os.environ.get("SKINGUARD_DDI_ROOT",r"D:\大三上\医学统计与数据分析\project\ddi_data"))
require(ddi/"ddi_metadata.csv")
require(ddi.parent/"PAD-UFES-20/metadata.csv")
if not (ddi/"Files_files").is_dir(): issues.append("DDI/Files_files missing")
sys.path.insert(0,str(T))
from demo_narration import cues
rows=list(cues())
for row in rows: require(V/"voice_Melo"/(row["id"]+".wav"))
print("Speech clips required:",len(rows))
check("backend",[sys.executable,"-B","-c","import sys, cv2, scipy, fastapi, uvicorn, PIL, imageio_ffmpeg, numpy, sklearn;print(sys.version.split()[0],imageio_ffmpeg.get_ffmpeg_version())"])
if Path(args.browser).is_file():
    check("recording",[args.browser,"-B","-c","import sys,playwright.sync_api,importlib.metadata;print(sys.version.split()[0],importlib.metadata.version('playwright'))"])
else: issues.append("Missing browser interpreter")
chrome = [Path(os.environ.get(k,""))/"Google/Chrome/Application/chrome.exe" for k in ("ProgramFiles","ProgramFiles(x86)","LOCALAPPDATA")]
if not (any(p.is_file() for p in chrome) or shutil.which("chrome")): issues.append("Check Chrome channel installation")
print("Mode:",args.mode, "Preflight issues:",len(issues))
for line in issues: print(line)
print("No capture or model endpoint calls. Run verify5.py for the actual trace and ledger check.")
sys.exit(int(bool(issues)))
