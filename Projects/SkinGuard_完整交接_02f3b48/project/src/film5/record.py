"""Capture one continuous, real local session. Use a separate private database for each take."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import time
from contextlib import contextmanager
from urllib.parse import urlsplit

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / ".runtime" / "video" / "revision5"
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
 const attach=()=>{const owner=document.querySelector('dialog[open]')||document.body;if(owner && ptr.parentNode!==owner)owner.appendChild(ptr)};
 document.addEventListener('DOMContentLoaded',()=>{
   attach();const d=document.getElementById('dialog');
   if(d)new MutationObserver(attach).observe(d,{attributes:true,attributeFilter:['open']});
 });
 document.addEventListener('mousemove',e=>{
   attach();ptr.style.display='block';ptr.style.transform='translate3d('+(e.clientX-2)+'px,'+(e.clientY-2)+'px,0)';
 },true);
 document.addEventListener('pointerdown',()=>ring.animate([{opacity:1,transform:'scale(.44)'},{opacity:.78,offset:.38},{opacity:0,transform:'scale(1.6)'}],{duration:590,easing:'ease-out'}),true);
})();
"""


@contextmanager
def service(python, folder, mode, fold):
    with socket.socket() as test:
        test.bind(("127.0.0.1", 0))
        port = test.getsockname()[1]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), SKINGUARD_STATE=str(folder / ("review_" + fold)),
               OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2",
               SKINGUARD_AGENT_MODE=mode, SKINGUARD_AGENT_BATCH=fold)
    cmd = [python, "-B", "-X", "utf8", "-m", "uvicorn", "service:app", "--app-dir", str(ROOT/"scripts/film5"),
           "--no-access-log", "--no-proxy-headers", "--host", "127.0.0.1", "--port", str(port)]
    with subprocess.Popen(cmd, env=env, cwd=ROOT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as p:
        try:
            for _ in range(250):
                if p.poll() is not None:
                    raise RuntimeError("Local station failed on startup")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=.2):
                        break
                except OSError:
                    time.sleep(.1)
            else:
                raise TimeoutError("Local station startup timeout")
            yield "http://127.0.0.1:" + str(port)
        finally:
            p.terminate()
            p.wait(timeout=12)


class Shoot:
    def __init__(self, page, folder, probe):
        self.page, self.folder, self.probe = page, folder, probe
        sealed=(STUDIO/'normal_paths.json').read_bytes()
        self.run=hashlib.sha256(sealed).hexdigest()
        assert self.run=='514377142887d3ad977cf4f22fd2b050e770f1598b32aa844730ee16a3d962ca'
        self.paths={x['id']:x for x in json.loads(sealed)['rows']}
        self.evaluation={x['id']:x for x in json.loads((STUDIO.parent/'revision4'/'joined_eval.json').read_bytes())['local']}
        self.markers, self.events, self.errors, self.trace = {}, [], [], []
        self.xy = (355, 123)
        self.start = time.perf_counter()
        page.on("pageerror", lambda exc: self.errors.append(str(exc)[:120]))
        page.on("response", self.response)
        page.on("requestfailed", lambda req: self.errors.append(str(req.failure) + " " + urlsplit(req.url).path))
        page.set_default_timeout(15500)

    def now(self):
        return round(time.perf_counter() - self.start, 3)

    def mark(self, label):
        self.markers[label] = self.now()
        print(label, self.markers[label], flush=True)

    def response(self, res):
        path = urlsplit(res.url).path
        if res.status >= 400:
            self.errors.append(str(res.status) + " " + path)
        if path.startswith(("/api/","/course/")):
            self.trace.append(dict(t=self.now(), branch=self.origins.index(res.url.split(path)[0]), path=re.sub("[0-9a-f]{32}", "session", path),
                                   method=res.request.method, status=res.status))

    def hold(self, seconds):
        self.page.wait_for_timeout(55 if self.probe else int(1000 * seconds))

    def snap(self, label):
        if self.probe:
            self.page.wait_for_timeout(220)
            self.page.screenshot(path=self.folder / (label + ".png"))

    def move(self, selector, sec=.64, frac=.5):
        if isinstance(selector, tuple):
            x, y = selector
        else:
            loc = self.page.locator(selector)
            loc.wait_for(state="visible")
            rect = loc.bounding_box()
            x, y = rect["x"] + rect["width"] * frac, rect["y"] + rect["height"] * .5
        assert 0 < x < 1920 and 0 < y < 993, (selector, x, y)
        x0, y0 = self.xy
        if not self.probe:
            start = time.perf_counter()
            while True:
                z = min(1., (time.perf_counter() - start) / sec)
                w = z * z * (3 - 2 * z)
                self.page.mouse.move(x0 + (x - x0) * w, y0 + (y - y0) * w)
                if z >= 1:
                    break
                self.page.wait_for_timeout(12)
        else:
            self.page.mouse.move(x, y)
        self.xy = (x, y)

    def click(self, selector, label, sec=.64, frac=.5):
        self.move(selector, sec, frac)
        self.hold(.19)
        x, y = self.xy
        if not self.page.locator(selector).evaluate("(el,pt)=>el.contains(document.elementFromPoint(...pt))", [x, y]):
            raise RuntimeError("Obscured click: " + selector)
        self.page.mouse.click(x, y, delay=60)
        self.mark(label)

    def ready(self, label):
        self.page.wait_for_function("id=>['error',id].includes(document.body.dataset.scene)",arg=label)
        if self.page.locator("#error").is_visible():
            raise RuntimeError(self.page.locator("#error").inner_text())
        self.mark(label)
        self.snap(label)

    def verify_case(self, did):
        p=self.page
        case=p.evaluate("""()=>({id:session.case_id, mode:queue.mode,fold:session.batch,width:queue.width,run:session.run,
           key:session.case.state.key,decision:session.case.state.decision.status,after,handoff,
           request:session.case.state.budget.request_human,version:session.case.state.version,measure,appraisal,
           flags:session.case.state.inspection.warnings,
           events:session.events.map(e=>({name:e.tool,status:e.status,ms:e.elapsed_ms,p:e.output.p,
             positive:e.output.positive,gray:e.output.gray,refs:e.output.panel?.map(r=>r.id),total:e.output.total,
             cards:e.output.cards?.map(c=>c.chunk_id),source:e.output.source,knowledge:e.output.knowledge,
             guard:e.output.guard,weight:e.output.weight,local:e.output.local,opinion:e.output.opinion,weak:e.output.weak}))})""")
        ex=self.paths[did]
        assert case["id"]==did and case["version"]==1 and case["width"]==.15
        assert case["mode"]=="local" and case["fold"]==ex["fold"]=="cv4"
        assert case['measure']['run']==case['run']==self.run
        assert case['measure']['texts']==30 and case['measure']['sources']==22 and case['measure']['pad']==1240
        assert case["decision"]==ex["route"] and case["request"]==(ex["route"]=="cap")
        assert ('ood_warning' in case['flags'])==ex['warning']
        events=case["events"]
        assert [e["name"] for e in events]==["open","retrieve","compare","initial_text","fusion"]+["expand"]*(len(ex["history"])-1)+["report"]
        assert all(e["status"]=="done" for e in events) and events[2]["source"]=="local_only"
        assert [j for e in events for j in (e.get("refs") or [])]==sum([r["refs"] for r in ex["history"]],[])
        assert all(case['appraisal'][k]==val for k,val in ex['initial_review'].items())
        assert events[3]['cards']==ex['initial_review']['documents'] and events[3]['source']=='stored_initial_text'
        assert case['appraisal']['external_calls']==0 and case['appraisal']['status']=='ok'
        for i,(actual,expected) in enumerate(zip(events[4:-1],ex["history"],strict=True)):
            assert abs(actual["p"]-expected["p"])<1.e-12 and actual["positive"]==expected["positive"]
            assert expected["cut"]==case["measure"]["cuts"][i] and actual["gray"]==(.35<=actual["p"]<=.65)
            assert (actual.get("cards") or [])==expected["cards"]
            if i:
                assert actual["knowledge"]=="local_medical_index" and actual["guard"]==expected["guard"]
                assert actual["weight"]==expected["weight"] and actual["local"]==expected["local"]
        if case["request"]:
            assert case["after"] is None and case["handoff"]["receipt_run"]==case["run"]
            assert case["handoff"]["source"]=="local_with_verified_prior_citations" and case["handoff"]["external_calls"]==0
            assert len(case["handoff"]["sources"])==3 and case['handoff']['current_response']=='invalid' and 'text_conflict' not in case['flags']
            assert p.locator('#checklist').evaluate('e=>e.clientHeight>=e.scrollHeight-1')
        else:
            assert case["handoff"] is None and case["after"]["truth"]==self.evaluation[did]['y']
        p.wait_for_function("() => [...document.querySelectorAll('#target img,#refs img')].filter(el=>el.complete&&el.naturalWidth>0).length===5")
        self.events.append(case)

    def capture(self, origins):
        self.origins=origins
        p=self.page
        p.goto(origins[0]+("/?probe=1" if self.probe else "/"),wait_until="load")
        self.ready("queue")
        p.evaluate("""()=>{window.swaps=[];const at=document.querySelector('#targetid');
        new MutationObserver(()=>window.swaps.push({id:at.textContent,
          empty:!document.querySelector('#target img,#refs img') && !document.querySelector('#bottom').textContent.trim(),
          reset:document.querySelector('#json').disabled && !document.querySelector('#log .score') && document.querySelector('#log').textContent.includes(at.textContent)})).observe(at,{childList:true});}""")
        self.hold(1.55)
        for did in (289,140,479):
            self.click("#pick"+str(did),"pick"+str(did),.55)
            scenes=["open","tone","refs"]+(["blend","knowledge"] if did==289 else [])+["first"]
            for sc in scenes:
                self.ready(sc+str(did))
            if did!=289:
                self.ready("round2_"+str(did))
                self.ready("round3_"+str(did))
            self.ready("report"+str(did))
            self.verify_case(did)
            if did==289:self.hold(3.55)
            if did==140:self.hold(3.70)
        self.hold(11.25)
        self.click("#openReview","handoff",.72)
        self.ready("review")
        self.hold(1.15)
        self.click("#benign","benign",.53)
        self.hold(.32)
        self.click("#score","issue",.48)
        self.hold(.26)
        self.click("#reason","reason",.43,.27)
        note="模型三轮都倾向恶性，训练库中最近的参照为良性，外部图库中则为恶性。我核对了病理记录，确认为表皮样囊肿，改判良性。"
        p.keyboard.insert_text(note)
        self.mark("written")
        self.snap("written")
        assert p.locator("#reason").evaluate("x=>x.scrollHeight<=x.clientHeight+1")
        self.hold(5.95)
        self.click("#save","submit",.54)
        self.ready("saved")
        self.receipt=p.evaluate("submitted")
        assert self.receipt["source"]=="simulated" and self.receipt["case_id"]==479 and self.receipt["issue"]=="score"
        assert self.receipt["verdict"]=="benign" and self.receipt["note"]==note
        self.geometry=p.evaluate("window.observed")
        self.swaps=p.evaluate("window.swaps")
        assert self.swaps==[dict(id="DDI_"+str(i),empty=True,reset=True) for i in (289,140,479)],self.swaps
        self.hold(2.95)
        self.mark("out")
        self.save()
        assert not self.errors,self.errors
        assert all(q["y"]<=918 and q["width"]<=q["box"]+1 for q in self.geometry),self.geometry

    def save(self):
        payload = dict(markers=self.markers, cases=self.events, trace=self.trace, errors=self.errors,
                       probe=self.probe, size=SIZE, review="simulated",swaps=getattr(self,"swaps",[]),geometry=getattr(self,"geometry",[]),receipt=getattr(self,"receipt",None))
        (self.folder / "trace.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), "utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--take", required=True)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--backend", default=os.environ.get("SKINGUARD_BACKEND", r"E:\anaconda\envs\medsam2\python.exe"))
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,40}", args.take):
        raise ValueError("Use a new, simple take name.")
    folder = STUDIO / args.take
    folder.mkdir(exist_ok=False, parents=True)
    with service(args.backend, folder, "local", "cv4") as local, sync_playwright() as pw:
        origins = [local]
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-background-networking"])
        ctx = browser.new_context(viewport=SIZE, device_scale_factor=1, locale="zh-CN",
                                  record_video_dir=folder, record_video_size=SIZE)
        ctx.add_init_script(script=POINTER)
        ctx.route("**/*", lambda route: route.continue_() if any(
                  route.request.url.startswith(uri + "/") for uri in origins) else route.abort())
        for uri in origins:
            res = ctx.request.get(uri + "/api/phase10/agent/queue")
            assert res.ok
        page = ctx.new_page()
        shoot = Shoot(page, folder, args.probe)
        video = page.video
        try:
            shoot.capture(origins)
        except Exception:
            page.screenshot(path=folder / "interrupted.png")
            shoot.save()
            raise
        finally:
            ctx.close()
            browser.close()
        dest = folder / "live.webm"
        Path(video.path()).rename(dest)
        print("Complete", dest.name, dest.stat().st_size, hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
