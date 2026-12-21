"""Editable A3 workflow figure. Shapes, connectors and real Chinese text, no bitmapped lettering."""
from pathlib import Path
from html import escape
import argparse,hashlib
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'.runtime/video/revision5/verified_diagram'
W,H=2400,1697
navy='#112e42';ink='#173449';muted='#496577';edge='#bfced5'
teal='#007864';blue='#1a5fa6';violet='#7542b1';amber='#975005';red='#a03543'
bg='#f3f7f8';white='#fff'
pale={blue:'#e7f0fb',teal:'#dff5ee',violet:'#f1eafa',amber:'#fff1d9',red:'#ffe7e7'}
def T(x,y,s,size=27,c=ink,b=400,anchor='start',limit=None):
    mx='' if limit is None else f' data-max="{limit}"'
    return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{b}" fill="{c}" text-anchor="{anchor}"{mx}>{escape(str(s))}</text>'
def R(x,y,w,h,c=white,r=17,border='none',sw=1):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}" stroke="{border}" stroke-width="{sw}"/>'
def circle(x,y,r,c):return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>'
def arrow(points,c=teal,dash=False,head=True,sw=5):
    end=f' marker-end="url(#a{c[1:]})"' if head else ''
    typ=' stroke-dasharray="11 9"' if dash else ''
    return f'<path d="M{" L".join(f"{u},{v}" for u,v in points)}" fill="none" stroke="{c}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round"{end}{typ}/>'
def flag(x,y,s,c=teal,w=78):
    return R(x-w/2,y-26,w,40,pale[c],10)+T(x,y+3,s,24,c,700,'middle',w-8)
def tag(x,y,title,color):
    return R(x,y,99,43,pale[color],9)+T(x+49,y+30,title,23,color,700,'middle',94)
def stage(x,y,w,h,tagline,title,lines,c,space=38,size=25):
    a=R(x,y,w,h,white,16,edge,2)+R(x+1,y+13,7,h-26,c,3)
    a+=T(x+27,y+43,tagline,23,c,650,limit=w-47)
    a+=T(x+27,y+94,title,32,navy,700,limit=w-44)
    for j,s in enumerate(lines):
        a+=T(x+27,y+141+space*j,s,size,muted if j<len(lines)-1 else c,500 if j<len(lines)-1 else 600,limit=w-47)
    return f'<g aria-label="{escape(title)}">{a}</g>'
def gate(x,y,w,title,index):
    a=R(x,y,w,236,'#fff9ef',19,'#dfb67b',2.6)
    cx=x+w/2;cy=y+62
    a+=f'<path d="M{cx-34} {cy} l34 -27 34 27 -34 27 Z" fill="#ffebbf" stroke="#ad6411" stroke-width="3"/>'
    a+=T(cx,cy+10,'?',29,amber,700,'middle')+T(cx,y+137,title,30,navy,700,'middle',w-21)
    a+=T(cx,y+189,index,22 if w<230 else 25,amber,600,'middle',w-20)
    return a
def segment(y,tag_,title,hint):
    return tag(63,y-34,tag_,teal)+T(189,y,title,34,navy,700)+T(2334,y,hint,25,muted,500,'end',1290)
def diagram():
    colors=[teal,blue,violet,amber,red,muted,navy]
    hdr=f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc" font-family="Microsoft YaHei UI,Microsoft YaHei,Noto Sans CJK SC,sans-serif">'
    hdr+='<title id="title">SkinGuard 从皮损照片到复核结论</title><desc id="desc">首轮视觉分类与文字辅助，三轮分流控制，转交摘要和模拟医生复核。</desc><defs>'
    for c in colors:
        hdr+=f'<marker id="a{c[1:]}" markerWidth="15" markerHeight="15" refX="12" refY="6" orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0 L13 6 L0 12 Z" fill="{c}"/></marker>'
    hdr+='</defs>'
    a=R(0,0,W,H,bg,0)+R(0,0,W,148,navy,0)
    a+=T(62,73,'SkinGuard',53,'#6ce7c6',700)+T(388,73,'从皮损照片到复核结论',48,white,700)
    a+=T(65,121,'BME1322     /     第五版     /     651 例视觉评估，另取 20 例验证文字评阅',25,'#c1d8df',500)
    for x,c,s in [(1270,'#83bdf6','视觉工具'),(1518,'#62dabe','本地处理'),(1766,'#d6b4ff','LLM'),(1934,'#ffd08e','规则判断'),(2175,'#ffacb1','人工')]:
        a+=circle(x,70,10,c)+T(x+23,79,s,26,white,500)
    a+=T(1260,120,'实线表示执行路径，紫色虚线表示辅助意见。',23,'#c1d8df',400)
    a+=segment(210,'第一步','初评收集图像与文字证据','文字评阅是初评的固定步骤。系统只用视觉概率决定分类和是否补查。')
    # The two streams converge at the initial report. Only its visual score leaves for routing.
    a+=R(62,248,317,481,white,18,edge,2)
    a+=T(90,301,'01   输入核验',31,navy,700)
    a+=R(92,338,252,132,'#eaf3f4',17)
    a+=R(159,364,117,81,'none',9,teal,5)+circle(245,387,9,teal)
    a+=arrow([(162,431),(198,395),(220,419),(237,406),(273,435)],teal,False,False,5)
    for j,l in enumerate(['读取 DDI 照片','核对文件哈希','匹配模型特征','建立本例记录']):
        a+=T(90,535+j*45,l,27,ink if j<3 else teal,600 if j==3 else 450,limit=265)
    a+=stage(442,248,390,224,'02   视觉分类','ResNet50 + ViT',['原图与增强图分别分类','得到四路视觉结果'],blue)
    a+=stage(893,248,390,224,'03   视觉融合','逻辑回归融合器',['用学习到的权重合并','输出校准前的视觉分'],blue)
    a+=stage(1344,248,390,224,'04   肤色估计与校准','ITA + 图像特征',['估计肤色组，FairCal 校准','输出初评恶性概率 p₀'],blue)
    a+=stage(442,505,390,224,'05   本地检索','图像近邻与关键词',['检索 2 张良性、2 张恶性','按病种和测量选至多 6 条'],teal)
    a+=stage(893,505,390,224,'06   LLM ①   /   初评','评阅匿名文字',['阅读测量分档与医学摘要','给出五档倾向分与引文'],violet)
    a+=stage(1344,505,390,224,'07   本地核验程序','核对证据与方向',['核验引用、冲突与训练依据','参照过弱或核验失败则弃权'],teal)
    for y,c in [(359,blue),(616,teal)]:
        for l,r in ((379,442),(832,893),(1283,1344),(1734,1795)):
            alt=(y==616 and l==1734)
            a+=arrow([(l+2,y),(r-4,y)],violet if alt else c,alt)
    a+=R(1795,248,540,481,'#eaf5f2',18,'#7cb9ad',2)
    a+=T(1824,298,'08   初评报告',30,teal,700)
    a+=T(1824,363,'视觉概率 p₀ 决定下一步',35,navy,700,limit=488)
    a+=T(1824,412,'达到本轮分类阈值，判为恶性。',26,ink,500)
    a+=T(1824,454,'低于该阈值，判为良性。',26,ink,500)
    a+=R(1824,487,482,2,'#aecdc6',0)
    a+=T(1824,546,'初评辅助分供复核时参考',29,violet,650)
    a+=T(1824,599,'98% 视觉概率 + 2% 文字倾向分',27,navy,650,limit=487)
    a+=T(1824,651,'若意见无效，或合成后会跨越',25,muted)
    a+=T(1824,690,'分类或灰区界限，沿用视觉概率。',25,muted)
    # The middle row continues right to left, each exit merges into the automatic report.
    a+=T(64,811,'第二步',25,teal,700)+T(196,811,'系统逐轮决定是否补查',34,navy,700)
    a+=T(727,810,'从右向左读。每轮用当轮视觉分判断，35% 和 65% 两端都计入灰区。',25,muted,500)
    a+=arrow([(2104,729),(2104,880)],blue)
    a+=flag(2104,804,'只传视觉分',blue,178)
    a+=gate(1910,882,425,'初评在灰区吗？','35% ≤ p₀ ≤ 65%')
    a+=stage(1322,847,480,307,'09   第一次补查   /   累计 8 张','BiomedCLIP 分析全图',['从训练库补充 4 张新参照','比较良、恶两类相似度','用逻辑回归融合新增证据','校准后得到第二轮分数 p₁'],blue,40,25)
    a+=gate(941,882,280,'仍在灰区吗？','35% ≤ p₁ ≤ 65%')
    a+=stage(363,847,473,307,'10   第二次补查   /   累计 12 张','中央视野与外部图库',['提取照片中央区域的特征','从 PAD-UFES-20 找 4 张参照','加入外库分类与相似度差','校准后得到第三轮分数 p₂'],blue,40,25)
    a+=gate(62,882,206,'仍在灰区？','35% ≤ p₂ ≤ 65%')
    for left,right in [(1802,1910),(1221,1322),(836,941),(268,363)]:
        a+=arrow([(right-2,1002),(left+3,1002)],amber)
        a+=flag((left+right)/2,971,'是',amber,61)
    a+=arrow([(216,1118),(216,1220),(2136,1220),(2136,1324)],teal)
    for x in (1081,2136):a+=arrow([(x,1118),(x,1217)],teal,False,False);a+=circle(x,1220,7,teal)
    for x in (216,1081,2136):a+=flag(x,1185,'否',teal,59)
    a+=flag(1607,1225,'任一轮离开灰区，立即停止补查',teal,430)
    a+=arrow([(106,1118),(106,1324)],amber)
    a+=flag(106,1185,'是',amber,59)
    a+=T(162,1295,'第三步    三轮仍在灰区，系统请求复核',32,navy,700)
    a+=stage(62,1326,614,249,'11   LLM ②   /   仅在转交后调用','整理摘要与处理异常',['LLM 选择依据，程序汇总三轮结果','本例新回执无效，核验同例旧选文','沿用三条资料，在本地重建摘要'],violet,39,25)
    a+=stage(751,1326,495,249,'12   人工复核   /   课程模拟','医生独立给出结论',['核对病理，选择良性、恶性','或无法判断，可补充理由','输出人工结论和问题环节'],red,39,25)
    a+=stage(1320,1326,476,249,'13   本地记录','保存复核版本',['自动报告 v1 与复核意见 v2','分别写入独立的记录表','自动评价只统计 v1'],teal,39,25)
    a+=stage(1881,1326,454,249,'自动结束   /   灰区外','输出当前轮判断',['显示倾向、分数与参照','记录轮次及停止原因','写入自动报告 v1'],teal,39,25)
    for l,r in ((676,751),(1246,1320)):a+=arrow([(l+3,1448),(r-4,1448)],teal)
    a+=R(62,1604,2273,2,edge,0)
    a+=T(63,1659,'本地文字库的 30 条摘要来自美国皮肤病学会、美国国家癌症研究所和 DermNet 的 22 个页面。外部图库含 1,240 张图像。',25,muted,500,limit=2250)
    return hdr+a+'</svg>'
def export(folder,preview):
    folder.mkdir(parents=True,exist_ok=True)
    svg=diagram()
    with sync_playwright() as pw:
        chrome=pw.chromium.launch(channel='chrome',headless=True,args=['--disable-background-networking'])
        page=chrome.new_page(viewport={'width':W,'height':H},device_scale_factor=1 if preview else 2)
        page.route('**/*',lambda x:x.abort())
        page.set_content('<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8"><style>body{margin:0}svg{display:block}@page{size:420mm 297mm;margin:0}@media print{svg{width:419.8mm;height:296.8mm}}</style></head><body>'+svg+'</body></html>')
        page.evaluate('document.fonts.ready')
        issues=page.evaluate("""()=>[...document.querySelectorAll('text')].flatMap(el=>{
          const b=el.getBBox();return b.x<0||b.y<0||b.x+b.width>2400||b.y+b.height>1697||
          (el.dataset.max && b.width>+el.dataset.max)?[[el.textContent,b.width,el.dataset.max]]:[]})""")
        print('Text geometry',issues,flush=True)
        page.screenshot(path=folder/('preview.png' if preview else 'workflow.png'))
        if issues:raise ValueError('Check diagram')
        if not preview:
            (folder/'workflow.svg').write_text(svg,'utf8')
            page.pdf(path=folder/'workflow.pdf',prefer_css_page_size=True,print_background=True,tagged=True)
        chrome.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preview',action='store_true');opt=p.parse_args()
    export(OUT,opt.preview)
