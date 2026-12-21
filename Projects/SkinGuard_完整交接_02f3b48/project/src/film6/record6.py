"""Capture one continuous local V6 recording with a private SQLite database per take."""
import argparse
import hashlib
import json
import os
import re
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / ".runtime" / "video" / "revision6"
SIZE = {"width": 1920, "height": 1080}

POINTER = """
(() => {
 const ptr=document.createElement('div');
 ptr.setAttribute('aria-hidden','true');
 ptr.style.cssText='display:none;position:fixed;left:0;top:0;width:36px;height:40px;z-index:2147483647;pointer-events:none;filter:drop-shadow(0 2px 3px #000b)';
 ptr.innerHTML='<svg width="33" height="38" viewBox="0 0 30 35"><path d="M2 2 3 29l7-7 6 11 5-3-6-11 11-1z" fill="white" stroke="#112636" stroke-width="2" stroke-linejoin="round"/></svg>';
 const ring=document.createElement('i');
 ring.style.cssText='position:absolute;top:-21px;left:-21px;width:44px;height:44px;box-sizing:border-box;border:3px solid #69f6ca;background:#51e9c533;border-radius:50%;opacity:0';
 ptr.appendChild(ring);
 const attach=()=>{if(document.body && ptr.parentNode!==document.body)document.body.appendChild(ptr)};
 document.addEventListener('DOMContentLoaded',attach);
 document.addEventListener('mousemove',e=>{
   attach();ptr.style.display='block';ptr.style.transform='translate3d('+(e.clientX-2)+'px,'+(e.clientY-2)+'px,0)';
 },true);
 document.addEventListener('pointerdown',()=>ring.animate([{opacity:1,transform:'scale(.44)'},{opacity:.78,offset:.38},{opacity:0,transform:'scale(1.6)'}],{duration:550,easing:'ease-out'}),true);
})();
"""


@contextmanager
def service(python, db_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(
        os.environ,
        PYTHONPATH=str(ROOT / "src"),
        SG6_DB=str(db_path),
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
    )
    cmd = [
        python, "-B", "-X", "utf8", "-m", "uvicorn", "station6:APP",
        "--app-dir", str(ROOT / "scripts/film6"),
        "--no-access-log", "--no-proxy-headers", "--host", "127.0.0.1", "--port", str(port),
    ]
    with subprocess.Popen(cmd, env=env, cwd=ROOT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
        try:
            for _ in range(250):
                if p.poll() is not None:
                    raise RuntimeError("station6 failed on startup")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise TimeoutError("station6 startup timeout")
            yield f"http://127.0.0.1:{port}"
        finally:
            p.terminate()
            p.wait(timeout=12)


class Shoot:
    def __init__(self, page, folder, probe, mode):
        self.page, self.folder, self.probe, self.mode = page, folder, probe, mode
        self.markers, self.events, self.errors, self.trace = {}, [], [], []
        self.xy = (355, 123)
        self.start = time.perf_counter()
        page.on("pageerror", lambda exc: self.errors.append(str(exc)[:120]))
        page.on("response", self.response)
        page.on("requestfailed", lambda req: self.errors.append(f"{req.failure} {urlsplit(req.url).path}"))
        page.set_default_timeout(20000)

    def now(self):
        return round(time.perf_counter() - self.start, 3)

    def mark(self, label):
        self.markers[label] = self.now()
        print(label, self.markers[label], flush=True)

    def response(self, res):
        path = urlsplit(res.url).path
        if res.status >= 400:
            self.errors.append(f"{res.status} {path}")
        if path.startswith(("/begin", "/step/", "/aggregates")):
            self.trace.append(dict(
                t=self.now(),
                path=re.sub(r"/[0-9a-f]{32}/", "/session/", path),
                method=res.request.method,
                status=res.status,
            ))

    def hold(self, seconds):
        self.page.wait_for_timeout(55 if self.probe else int(1000 * seconds))

    def snap(self, label):
        if self.probe:
            self.page.wait_for_timeout(180)
            self.page.screenshot(path=self.folder / f"{label}.png")

    def move(self, selector, sec=0.55, frac=0.5):
        loc = self.page.locator(selector)
        loc.wait_for(state="visible")
        rect = loc.bounding_box()
        x, y = rect["x"] + rect["width"] * frac, rect["y"] + rect["height"] * 0.5
        assert 0 < x < 1920 and 0 < y < 993, (selector, x, y)
        x0, y0 = self.xy
        if not self.probe:
            start = time.perf_counter()
            while True:
                z = min(1.0, (time.perf_counter() - start) / sec)
                w = z * z * (3 - 2 * z)
                self.page.mouse.move(x0 + (x - x0) * w, y0 + (y - y0) * w)
                if z >= 1.0:
                    break
                self.page.wait_for_timeout(12)
        else:
            self.page.mouse.move(x, y)
        self.xy = (x, y)

    def click(self, selector, label, sec=0.55, frac=0.5):
        self.move(selector, sec, frac)
        self.hold(0.15)
        x, y = self.xy
        self.page.mouse.click(x, y, delay=55)
        self.mark(label)

    def ready(self, label):
        self.page.wait_for_function("id => ['error', id].includes(document.body.dataset.scene)", arg=label)
        if self.page.locator("#error").is_visible():
            raise RuntimeError(self.page.locator("#error").inner_text())
        self.mark(label)
        self.snap(label)

    def capture(self, origin):
        p = self.page
        qs = f"?mode={self.mode}" + ("&probe=1" if self.probe else "")
        p.goto(f"{origin}/{qs}", wait_until="load")
        self.ready("queue")
        self.hold(3.90)

        # Case 0: DDI_315
        self.click("#pick0", "pick_0")
        for sc in ("open_0", "measure_0", "first_0", "knowledge_0", "combine_0", "done_0"):
            self.ready(sc)
        self.hold(3.85)

        # Case 1: DDI_140
        self.click("#pick1", "pick_1")
        for sc in ("open_1", "measure_1", "first_1", "knowledge_1", "combine_1", "extra_1_2", "extra_1_3", "done_1"):
            self.ready(sc)
        self.hold(3.90)

        # Case 2: DDI_479
        self.click("#pick2", "pick_2")
        for sc in ("open_2", "measure_2", "first_2", "knowledge_2", "combine_2", "extra_2_2", "extra_2_3", "brief_2", "review_2"):
            self.ready(sc)
        self.hold(3.30)
        self.click("#v_benign", "verdict_2", 0.45)
        self.hold(0.25)
        self.click("#i_model", "issue_2", 0.45)
        self.hold(0.20)
        self.click("#reason", "reason_2", 0.40, 0.30)
        note = "模型三轮均倾向恶性，但病理明确为表皮样囊肿，模拟医生改判良性。"
        p.keyboard.insert_text(note)
        self.mark("written")
        self.snap("written")
        self.hold(4.70)
        self.click("#submitSign", "submit_2", 0.45)
        self.ready("saved_2")
        self.hold(3.30)
        self.mark("out")

        self.geometry = p.evaluate("window.observed")
        assert not self.errors, self.errors
        assert all(q["y"] <= 918 and q["width"] <= q["box"] + 1 for q in self.geometry), self.geometry
        payload = dict(
            mode=self.mode,
            markers=self.markers,
            trace=self.trace,
            errors=self.errors,
            probe=self.probe,
            size=SIZE,
            geometry=self.geometry,
        )
        (self.folder / "trace.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--take", default="take01")
    ap.add_argument("--mode", choices=("photo", "numbers"), default="photo")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--backend", default=os.environ.get("SKINGUARD_BACKEND", r"E:\anaconda\envs\medsam2\python.exe"))
    args = ap.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,40}", args.take):
        raise ValueError("Invalid take name")
    folder = STUDIO / args.take
    folder.mkdir(parents=True, exist_ok=True)
    db_path = folder / "station6.sqlite"
    if db_path.exists():
        db_path.unlink()
    with service(args.backend, db_path) as origin, sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-background-networking"])
        ctx = browser.new_context(viewport=SIZE, device_scale_factor=1, locale="zh-CN",
                                  record_video_dir=folder, record_video_size=SIZE)
        ctx.add_init_script(script=POINTER)
        ctx.route("**/*", lambda route: route.continue_() if route.request.url.startswith(origin + "/") else route.abort())
        page = ctx.new_page()
        shoot = Shoot(page, folder, args.probe, args.mode)
        video = page.video
        try:
            shoot.capture(origin)
        except Exception:
            page.screenshot(path=folder / "interrupted.png")
            raise
        finally:
            ctx.close()
            browser.close()
        dest = folder / "live.webm"
        if dest.exists():
            dest.unlink()
        Path(video.path()).rename(dest)
        print("Complete", dest.name, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
