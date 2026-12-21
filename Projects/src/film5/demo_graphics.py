"""Typeset the explanatory graphics in Chromium. The working desk is a separate, continuous recording."""
from pathlib import Path
import base64,hashlib
import argparse
import html
import json
import os
import subprocess
import sys
import math
from playwright.sync_api import sync_playwright
from demo_narration import STUDIO, HEAD, ENDING

ROOT = Path(__file__).resolve().parents[2]
FPS, WIDTH, HEIGHT = 25, 1920, 1080
DURATIONS = {"intro": HEAD, "outro": ENDING}
LEGACY=STUDIO.parent/'revision4'
TRIAL=json.loads((STUDIO/'initial_text.json').read_bytes())
assert hashlib.sha256((STUDIO/'initial_text.json').read_bytes()).hexdigest()=='359a61a53254eddb395dc12643e0bed1a87acd82a31b5c932b4e89b6e34bc1f1'
assert len(TRIAL['first'])==20 and sum(t['weight']>0 for t in TRIAL['first'])==2
FACT = json.loads((LEGACY / "analysis.json").read_text("utf8"))
assert hashlib.sha256((LEGACY/'analysis.json').read_bytes()).hexdigest()=='70ad4e4465bef8606ffdf2b459baa0d6a3a018317d1635fd3fcb169c06db0c3e'
PHOTO=base64.b64encode((LEGACY/'opening.jpg').read_bytes()).decode('ascii')
assert hashlib.sha256((LEGACY/'opening.jpg').read_bytes()).hexdigest()==(LEGACY/'opening.sha256').read_text('ascii')
WHITE, GREEN, AMBER, NOTE, DIM, SLATE = "#f0f7fc", "#6ce7c6", "#ffca80", "#bbccda", "#8faabe", "#1b303f"
FONT = "Microsoft YaHei UI, Microsoft YaHei, sans-serif"
NUM = "Bahnschrift, Segoe UI, Microsoft YaHei UI, sans-serif"
LOGO = (ROOT / "web" / "mark.svg").read_text("utf8").split(">", 1)[1].split("</svg>")[0]


def txt(x, y, value, size=34, color=WHITE, bold=400, anchor="start", number=False, spacing=0):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-family="{NUM if number else FONT}" '
            f'font-size="{size}" font-weight="{bold}" text-anchor="{anchor}" letter-spacing="{spacing}">'
            f'{html.escape(str(value))}</text>')


def rect(x, y, w, h, color, r=0, opacity=1):
    return f'<rect x="{x}" y="{y}" width="{max(0,w)}" height="{h}" fill="{color}" rx="{r}" opacity="{opacity}"/>'


def line(x, y, x2, y2, color=SLATE, sw=2, dash="none"):
    return (f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" '
            f'stroke-width="{sw}" stroke-dasharray="{dash}" stroke-linecap="round"/>')


def dot(x, y, r, c, op=1):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}" opacity="{op}"/>'


def ease(t, start, length=.58):
    t = min(1., max(0., (t - start) / length))
    return round(t*t*(3-2*t), 4)


def enter(t, start, body, duration=.58, dy=20):
    v = ease(t, start, duration)
    return "" if not v else f'<g transform="translate(0,{(1-v)*dy})" opacity="{v}">{body}</g>'


def shell(inner, section, step):
    header = '<g transform="translate(104,58) scale(1.16)">' + LOGO + "</g>"
    header += txt(166, 98, "Skin", 43, WHITE, 600, number=True) + txt(248, 98, "Guard", 43, GREEN, 600, number=True)
    header += line(416, 66, 416, 104, "#365061") + txt(451, 96, "BME1322    /    AI FOR A REAL PROBLEM", 25, DIM, 500, number=True, spacing=1)
    header += txt(1645, 96, section, 27, NOTE, 500, "end")
    header += txt(1812, 98, f"0{step}   /   05", 30, GREEN, 600, "end", True)
    header += line(104, 143, 1816, 143, "#243746") + line(104, 143, 104 + step*342.4, 143, "#4bc6b1", 3)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
    <defs><radialGradient id="light" cx=".74" cy=".37" r=".81">
    <stop offset="0" stop-color="#102932"/><stop offset="1" stop-color="#080f17"/></radialGradient></defs>
    {rect(0,0,1920,1080,'url(#light)')}{header}{inner}
    {line(104,920,1816,920,'#213747')}{rect(0,922,1920,158,'#0a1119')}</svg>"""


def heading(time, name, sub):
    return enter(time, -.25, txt(104, 250, name, 61, WHITE, 700) + txt(107, 317, sub, 32, NOTE), .65)


ACCENT="#8fbdf5"
PANEL="#102330"
ROSE="#ffae9e"
S=FACT['stats']['local']
RAW=FACT['stats']['baseline']
PRIOR=FACT['stats']['prior']
DIR=S['direct']
A,D,E,X,H=[S[k]['n'] for k in ('all','direct','gray','exit','cap')]
assert (A,D,E,X,H)==(651,528,123,72,51)
assert [S['exit'][x] for x in ('correct','fixed','spoiled','fn')]==[52,24,8,11]
assert (PRIOR['exit']['n'],PRIOR['exit']['correct'],PRIOR['exit']['fn'])==(18,10,1)
assert all((r['aux']>=.35 and r['aux']<=.65)==(.35<=r['visual']<=.65) for r in TRIAL['first'])
assert [j['all']['correct'] for j in (RAW,PRIOR,S)]==[487,500,515]
def pct(v):return f'{v:.1%}'
def gap(field,key):return f"{100*field['gap'][key]:.1f}"
def dot_label(x,y,color,text):
    return dot(x,y-10,9,color)+txt(x+24,y,text,28,NOTE,500)
def arrow(x,y,l=80,c='#5abfac'):
    return (line(x,y,x+l,y,c,4)+line(x+l-15,y-12,x+l,y,c,4)+line(x+l-15,y+12,x+l,y,c,4))
def question(t):
    body=heading(t,'一张皮损照片，医生如何判断良恶性？','皮肤科门诊   /   遇到难以判断的病例，医生需要相似病例作参照，也需要知道该核实什么。')
    a=rect(104,383,650,466,'#102431',20)+rect(120,399,618,368,'#03090e',12)
    a+=f'<image x="121" y="399" width="616" height="368" preserveAspectRatio="xMidYMid meet" href="data:image/jpeg;base64,{PHOTO}"/>'
    a+=txt(143,819,'病例照片',30,WHITE,600)+txt(708,819,'DDI_289',30,DIM,500,'end',True)
    body+=enter(t,.24,a)
    a=txt(852,430,'初评任务',31,NOTE,600)
    for i,(title,caption,c,bg) in enumerate([('良性','阴性',GREEN,'#133734'),('恶性','阳性',AMBER,'#342a23')]):
        x=852+i*493
        a+=rect(x,466,466,119,bg,14)+txt(x+42,543,title,50,c,650)+txt(x+410,539,caption,32,NOTE,500,'end')
    body+=enter(t,.68,a)
    a=line(853,648,1810,648,'#38505c')+txt(852,725,'颜色、纹理与周围肤色',43,WHITE,600)
    a+=txt(852,793,'系统提取图像特征，再按估计肤色校准初评。',33,NOTE,500)
    body+=enter(t,4.85,a)
    return shell(body,'问题与使用者',1)
def workflow(t):
    body=heading(t,'系统如何决定下一步？','复核智能体记录每轮证据，按视觉分选择下一步。三个病例均在初评时加入 LLM 文字评阅。')
    for i,(name,desc,more) in enumerate([
        ('视觉分类','ResNet50 与 ViT','系统融合原图和增强图的判断'),
        ('肤色估计','颜色指标与图像特征','系统按估计肤色组校准概率'),
        ('相似病例检索','训练库中的良性与恶性照片','首批供对比，补查时加入相似度差')]):
        x=104+i*580
        c=(ACCENT,GREEN,AMBER)[i]
        a=rect(x,378,550,230,PANEL,16)+txt(x+31,440,f'0{i+1}',30,c,600,number=True)+txt(x+97,441,name,36,WHITE,600)
        a+=txt(x+31,511,desc,29,c,600)+txt(x+31,568,more,26,NOTE)
        body+=enter(t,.15+i*.47,a)
    a=txt(108,697,'每轮自动判断',31,NOTE,600)
    a+=line(355,687,1807,687,'#2c4554')+dot(355,687,6,GREEN)
    stages=[('得出结果','系统自动结束'),('仍不确定','系统补查，最多两次'),('三轮后仍不确定','系统转交医生复核')]
    for i,(title,sub) in enumerate(stages):
        x=106+i*580
        a+=txt(x,769,title,35,WHITE,600)+txt(x,835,sub,31,(GREEN,ACCENT,AMBER)[i],500)
        if i<2:a+=line(x+520,737,x+520,853,'#29404e')
    body+=enter(t,3.52,a,.52)
    return shell(body,'方案与智能体闭环',2)
def matrix(t):
    body=heading(t,f'{A} 例中，{D} 例在初评后直接结束','DDI 五折验证   /   视觉决策与病理记录对照   /   其余 123 例进入补查')
    a=txt(106,421,'初评直接结束的 528 例',31,NOTE,600)
    a+=txt(520,496,'系统判良性',30,WHITE,600,'middle')+txt(843,496,'系统判恶性',30,WHITE,600,'middle')
    for i,name in enumerate(('病理良性','病理恶性')):
        y=524+158*i
        a+=txt(107,y+84,name,33,WHITE,600)
        for j in range(2):
            x=364+j*323;correct=i==j
            value=DIR[(('tn','fp'),('fn','tp'))[i][j]]
            a+=rect(x,y,311,145,'#153b38' if correct else '#352a24',13)
            a+=txt(x+155,y+75,value,62,GREEN if correct else AMBER,650,'middle',True)
            a+=txt(x+155,y+117,'正确' if correct else ('漏检' if i else '误报'),24,NOTE,500,'middle')
    body+=enter(t,.48,a)
    a=line(1077,402,1077,836,'#2f4858')
    a+=txt(1154,445,'直接结束病例的准确率',31,NOTE,600)
    a+=txt(1148,594,pct(DIR['accuracy']),127,GREEN,600,number=True)
    a+=txt(1155,663,f"判对 {DIR['correct']} 例，共 {D} 例",36,WHITE,600)
    a+=line(1155,711,1790,711,'#29414f')
    a+=txt(1154,779,'104 例恶性病变中，',32,NOTE,500)+txt(1154,839,'系统漏检了 77 例。',42,AMBER,600)
    return shell(body+enter(t,2.2,a),'结果与基线对照',4)
def retries(t):
    e=S['exit'];a=PRIOR['exit']
    body=heading(t,'增加医学图像证据后，更多病例离开灰区','同一批 123 例   /   灰区固定为 35% 至 65%   /   最多补查两次')
    top=txt(107,398,'补查方案',28,DIM,500)+txt(571,398,'离开灰区的比例',28,DIM,500)
    top+=txt(1431,398,'离开后判对',28,DIM,500,'middle')+txt(1729,398,'转交复核',28,DIM,500,'middle')
    body+=enter(t,.01,top)
    for j,(name,row,c,caption) in enumerate([('原有补查',a,ACCENT,'增加同库的相似病例'),('新版补查',e,GREEN,'医学图像特征与外部图库')]):
        y=488+142*j
        g=txt(106,y,name,39,WHITE,600)+txt(106,y+46,caption,25,NOTE)
        g+=rect(572,y-25,445,31,'#223c4c',7)+rect(572,y-25,445*row['n']/E*ease(t,.64+j*.3,.8),31,c,7)
        g+=txt(1060,y+5,pct(row['n']/E),44,c,600,number=True)+txt(572,y+46,f"{row['n']} / {E} 例",27,NOTE,500,number=True)
        g+=txt(1431,y+5,pct(row['accuracy']),47,c,600,'middle',True)+txt(1431,y+46,f"{row['correct']} / {row['n']} 例",27,NOTE,500,'middle',True)
        g+=txt(1730,y+7,f"{E-row['n']} 例",44,WHITE,600,'middle')
        body+=enter(t,.25+j*.44,g)
    a=line(105,722,1815,722,'#314854')+txt(107,785,'新版离开灰区的 72 例中，初评错的 36 例改对 24 例（66.7%），另有 8 例改错。',32,WHITE,600)
    body+=enter(t,5.40,a)
    a=txt(107,858,'另测 20 例初评文字意见，2 例计入辅助分。分类、补查与转交均由视觉分决定。',29,NOTE,500)
    return shell(body+enter(t,10.95,a),'补查结果与对照',4)
def overall(t):
    body=heading(t,'视觉流程判对 515 例，仍需减少恶性漏判','共 651 例，按人工介入前的末轮判断统计。组间差距取三个肤色组准确率的最高值减最低值。')
    header=txt(105,407,'模型或流程',29,DIM,500)+txt(623,407,'总体准确率',29,DIM,500)
    header+=txt(1373,407,'组间差距',29,DIM,500,'middle')+txt(1702,407,'恶性漏判',29,DIM,500,'middle')
    body+=enter(t,.01,header)
    for j,(title,q,c) in enumerate([('ResNet50 单模型',RAW,ACCENT),('原有流程',PRIOR,NOTE),('新版视觉流程',S,GREEN)]):
        y=479+90*j
        row=txt(105,y,title,35,WHITE,600)
        row+=rect(624,y-27,353,26,'#213c4b',5)+rect(624,y-27,353*q['all']['accuracy']*ease(t,.43+j*.21,.93),26,c,5)
        row+=txt(1012,y+2,pct(q['all']['accuracy']),42,c,600,number=True)
        row+=txt(1373,y,gap(q,'accuracy')+' 个百分点',32,c,600,'middle')
        row+=txt(1702,y,str(q['all']['fn'])+' / 166',37,AMBER if j==2 else NOTE,550,'middle',True)
        body+=enter(t,.18+j*.21,row)
    a=rect(104,728,1710,147,'#272722',15)+rect(104,728,7,147,AMBER,4)
    a+=txt(145,789,'离开灰区的病例中，原有流程漏判恶性 1 例，新版漏判 11 例。',37,AMBER,600)
    a+=txt(145,844,'其中 8 例从恶性改判为良性。下一步优先复核这类改判。',30,WHITE,500)
    return shell(body+enter(t,9.14,a),'基线对照与已知局限',5)
def frame(part,t):
    if part=='intro':return question(t) if t<10.56 else workflow(t-10.56)
    if t<12.98:return matrix(t)
    if t<30.67:return retries(t-12.98)
    return overall(t-30.67)


def screen(page, svg):
    return page.evaluate("""svg=>{document.body.innerHTML=svg;const bad=[];
      for (const el of document.querySelectorAll('text')) {
        const b=el.getBoundingClientRect();
        if(b.left<0||b.right>1920||b.bottom>917)bad.push(el.textContent);
      }
      return bad;}""", svg)


def render(page, executable, part, preview):
    folder = STUDIO / "graphics"
    folder.mkdir(exist_ok=True)
    if preview:
        spots = (4,9,18) if part == "intro" else (10,29,45)
        for t in spots:
            bad = screen(page, frame(part,t))
            if bad:
                raise ValueError(bad)
            page.screenshot(path=folder/f"{part}{t}.png")
        return
    dest = folder / (part + ".mp4")
    cmd = [executable, "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS),
           "-vcodec","mjpeg","-i","pipe:0","-an","-c:v","libx264","-crf","12","-pix_fmt","yuv420p",
           "-preset","fast","-threads","5",str(dest)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    previous = None
    data = None
    unique = 0
    try:
        for i in range(round(DURATIONS[part]*FPS)):
            svg = frame(part, i/FPS)
            if svg != previous:
                bad = screen(page,svg)
                if bad:
                    raise ValueError(bad)
                data = page.screenshot(type="jpeg", quality=98)
                previous = svg
                unique += 1
            proc.stdin.write(data)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Graphic stream failed")
    print(part, "frames", i+1, "unique", unique, "bytes", dest.stat().st_size, flush=True)


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--preview", action="store_true")
    args.add_argument("--part", choices=("intro","outro","both"),default="both")
    args.add_argument("--ffmpeg",default=os.environ.get("SKINGUARD_FFMPEG","ffmpeg"))
    opt = args.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome",headless=True,args=["--disable-background-networking"])
        page = browser.new_page(viewport={"width":WIDTH,"height":HEIGHT},device_scale_factor=1)
        page.route("**/*", lambda route:route.abort())
        page.set_content('<!doctype html><meta charset=utf-8><style>body{margin:0;background:#080f17;overflow:hidden}svg{display:block}</style>')
        for part in DURATIONS if opt.part=="both" else [opt.part]:
            render(page, opt.ffmpeg, part, opt.preview)
        browser.close()


if __name__ == "__main__":
    main()
