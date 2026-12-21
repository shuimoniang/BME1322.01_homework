"""Render V6 opening and closing analytical graphics (1920x1080, 25fps) with concise dark architecture diagram."""
import argparse
import base64
import csv
import html
import os
import subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / ".runtime" / "video" / "revision6"
SCAN = ROOT / ".runtime" / "experiments" / "p0_neighbor_scan_20261217"
DELIVERY = ROOT / "submission_v6" / "project"
FPS, WIDTH, HEIGHT = 25, 1920, 1080
HEAD = 17.50
ENDING = 36.80
DURATIONS = {"intro": HEAD, "outro": ENDING}

WHITE, GREEN, AMBER, NOTE, DIM, SLATE, ACCENT, PANEL, PURPLE = (
    "#f0f7fc", "#6ce7c6", "#ffca80", "#bbccda", "#8faabe", "#1b303f", "#8fbdf5", "#102330", "#bfb4ff"
)
FONT = "Microsoft YaHei UI, Microsoft YaHei, sans-serif"
NUM = "Bahnschrift, Segoe UI, Microsoft YaHei UI, sans-serif"
LOGO = (ROOT / "web" / "mark.svg").read_text("utf8").split(">", 1)[1].split("</svg>")[0]
OPEN_JPG = base64.b64encode((STUDIO.parent / "revision4" / "opening.jpg").read_bytes()).decode("ascii")


def load_v6_stats():
    with (SCAN / "scale_summary.csv").open(encoding="utf-8-sig") as f:
        summary = {r["arm"]: r for r in csv.DictReader(f)}
    with (SCAN / "scale_groups.csv").open(encoding="utf-8-sig") as f:
        groups = {f"{r['arm']}_{r['group']}": r for r in csv.DictReader(f)}
    return summary, groups


SUMMARY, GROUPS = load_v6_stats()
CHOSEN = SUMMARY["chosen_5"]
HALF = SUMMARY["half_5"]
C_DIR = GROUPS["chosen_5_direct"]


def txt(x, y, value, size=34, color=WHITE, bold=400, anchor="start", number=False):
    return (f'<text x="{x}" y="{y}" fill="{color}" font-family="{NUM if number else FONT}" '
            f'font-size="{size}" font-weight="{bold}" text-anchor="{anchor}">{html.escape(str(value))}</text>')


def rect(x, y, w, h, color, r=0, opacity=1, stroke="none", sw=0):
    st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke != "none" else ""
    return f'<rect x="{x}" y="{y}" width="{max(0, w)}" height="{h}" fill="{color}" rx="{r}" opacity="{opacity}"{st}/>'


def line(x, y, x2, y2, color=SLATE, sw=2, dash="none"):
    d = f' stroke-dasharray="{dash}"' if dash != "none" else ""
    return f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"{d}/>'


def arrow(x1, y1, x2, y2, color="#4fc2aa", sw=3):
    import math
    ang = math.atan2(y2 - y1, x2 - x1)
    hx, hy = x2 - 12 * math.cos(ang - 0.45), y2 - 12 * math.sin(ang - 0.45)
    hx2, hy2 = x2 - 12 * math.cos(ang + 0.45), y2 - 12 * math.sin(ang + 0.45)
    return line(x1, y1, x2, y2, color, sw) + f'<polygon points="{x2},{y2} {hx:.1f},{hy:.1f} {hx2:.1f},{hy2:.1f}" fill="{color}"/>'


def ease(t, start, length=0.55):
    t = min(1.0, max(0.0, (t - start) / length))
    return round(t * t * (3 - 2 * t), 4)


def enter(t, start, body, duration=0.55, dy=18):
    v = ease(t, start, duration)
    return "" if not v else f'<g transform="translate(0,{(1-v)*dy})" opacity="{v}">{body}</g>'


def shell(inner, section, step, total_steps=5):
    header = '<g transform="translate(104,58) scale(1.16)">' + LOGO + "</g>"
    header += txt(166, 98, "Skin", 43, WHITE, 600, number=True) + txt(248, 98, "Guard", 43, GREEN, 600, number=True)
    header += line(416, 66, 416, 104, "#365061") + txt(451, 96, "BME1322  /  单控制器确定性复核智能体", 25, DIM, 500)
    header += txt(1645, 96, section, 27, NOTE, 500, "end")
    header += txt(1812, 98, f"0{step}  /  0{total_steps}", 30, GREEN, 600, "end", True)
    header += line(104, 143, 1816, 143, "#243746") + line(104, 143, 104 + step * (1712 / total_steps), 143, "#4bc6b1", 3)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1920" height="1080" viewBox="0 0 1920 1080">
    <defs><radialGradient id="light" cx=".74" cy=".37" r=".81">
    <stop offset="0" stop-color="#102932"/><stop offset="1" stop-color="#080f17"/></radialGradient></defs>
    {rect(0,0,1920,1080,'url(#light)')}{header}{inner}
    {line(104,920,1816,920,'#213747')}{rect(0,922,1920,158,'#0a1119')}</svg>"""


def heading(t, name, sub):
    return enter(t, -0.2, txt(104, 248, name, 58, WHITE, 700) + txt(107, 312, sub, 30, NOTE), 0.6)


def intro_problem(t):
    body = heading(t, "临床照片分诊：围绕周围肤色适应视觉差异", "皮肤科医生需判断病灶良恶性，而周围肤色会直接影响视觉对比与模型表现。")
    left = rect(104, 378, 620, 466, PANEL, 20) + rect(120, 394, 588, 372, "#03090e", 12)
    left += f'<image x="120" y="394" width="588" height="372" preserveAspectRatio="xMidYMid meet" href="data:image/jpeg;base64,{OPEN_JPG}"/>'
    left += txt(144, 816, "临床皮损初筛场景", 28, WHITE, 600) + txt(684, 816, "DDI 实测数据集", 24, DIM, 500, "end")
    body += enter(t, 0.2, left)
    right = rect(780, 378, 1036, 212, PANEL, 16) + txt(820, 442, "核心痛点：跨肤色对比差异与单模型盲区", 34, AMBER, 600)
    right += txt(820, 500, "1. 周围肤色偏深时，病灶边界与色素反差下降，常规分类模型更易漏检或偏移；", 26, NOTE)
    right += txt(820, 548, "2. 仅靠单个黑盒概率打分，缺乏可对比的图像参照与临床医学依据。", 26, NOTE)
    body += enter(t, 0.8, right)
    r2 = rect(780, 620, 1036, 224, "#102e2e", 16) + txt(820, 684, "应对思路：单控制器复核智能体 + 多元素融合", 34, GREEN, 600)
    r2 += txt(820, 744, "按估计肤色动态调整双模型权重，结合相似病例参考分数与核验后的资料意见。", 26, WHITE)
    r2 += txt(820, 796, "置信度较低（35%–65%）时自主触发闭环补查，仍不确定则打包证据转交医生。", 25, NOTE)
    body += enter(t, 5.4, r2)
    return shell(body, "问题与使用者", 1)


def concise_diagram_svg(animate_t=10.0):
    """Draw a clean, concise, dark-themed architecture diagram matching actual collaboration paths."""
    g = ""
    # Column 1: Input & Skin tone (x=104..404)
    c1 = rect(104, 382, 300, 195, PANEL, 16, stroke="#2d4c61", sw=2)
    c1 += txt(132, 434, "01 输入与感知", 22, ACCENT, 600)
    c1 += txt(132, 482, "皮损照片输入", 30, WHITE, 650)
    c1 += txt(132, 526, "ResNet50 / ViT 特征", 23, NOTE)
    c1 += txt(132, 558, "外围 ITA + 肤色估计", 23, GREEN)
    g += enter(animate_t, 0.1, c1)

    # Column 2: 3 Evidence Tools (x=474..934)
    tools = [
        (366, "按估计肤色微调双模型权重", "两个在不同肤色有差异的模型动态融合", ACCENT),
        (518, "相似病例参考分数（2 良 2 恶）", "严格折内检索并计算组间余弦差", GREEN),
        (670, "本地形态资料与文字评阅", "检索皮肤科形态资料，程序审计防越权", PURPLE),
    ]
    for idx, (y, title_s, sub_s, col) in enumerate(tools):
        b = rect(474, y, 460, 122, PANEL, 14, stroke="#2e4e63", sw=1.8)
        b += rect(474, y, 7, 122, col, 3)
        b += txt(502, y + 48, title_s, 27, WHITE, 650)
        b += txt(502, y + 92, sub_s, 21, NOTE)
        g += enter(animate_t, 0.35 + idx * 0.25, b)
        g += enter(animate_t, 0.4 + idx * 0.25, arrow(404, 480, 470, y + 61, col, 2.5))

    # Column 3: Rule Fusion + Gate (x=1004..1384)
    c3 = rect(1004, 382, 380, 215, "#102e2e", 16, stroke="#346e68", sw=2)
    c3 += txt(1032, 434, "02 规则融合与 FairCal", 22, GREEN, 600)
    c3 += txt(1032, 484, "受规则约束的多元素融合", 29, WHITE, 650)
    c3 += txt(1032, 528, "文字仅在程序核验通过时微调", 22, NOTE)
    c3 += txt(1032, 562, "FairCal 对齐估计肤色阈值", 22, GREEN)
    g += enter(animate_t, 0.9, c3)
    for y, _, _, col in tools:
        g += enter(animate_t, 0.9, arrow(934, y + 61, 1000, 488, col, 2.5))

    gate = rect(1004, 636, 380, 156, "#2c261f", 16, stroke="#745f3f", sw=2)
    gate += txt(1032, 686, "置信度判定（35%–65%）", 26, AMBER, 650)
    gate += txt(1032, 730, "概率落入低置信区间时：", 22, WHITE)
    gate += txt(1032, 766, "自主触发闭环补查（最多 2 轮）", 22, AMBER)
    g += enter(animate_t, 1.3, gate) + enter(animate_t, 1.3, arrow(1194, 597, 1194, 632, AMBER, 3))

    # Closed loop back arrow (PAD + BiomedCLIP)
    loop_box = rect(474, 814, 910, 72, "#132938", 12, stroke="#3b6b8a", sw=1.8)
    loop_box += txt(929, 858, "闭环补查（全图 BiomedCLIP + DDI 新参照 → 中央区 + PAD 外部图库）重新评估概率", 20, ACCENT, 600, "middle")
    g += enter(animate_t, 1.6, loop_box)
    g += enter(animate_t, 1.6, arrow(1194, 792, 1194, 812, ACCENT, 2.5))
    g += enter(animate_t, 1.6, arrow(474, 850, 254, 581, ACCENT, 2.5))

    # Column 4: Two Outcomes (x=1454..1816)
    o1 = rect(1454, 382, 362, 185, "#102e2e", 16, stroke="#3b7a72", sw=2)
    o1 += txt(1482, 434, "出口 A：高置信自动结案", 24, GREEN, 650)
    o1 += txt(1482, 484, "概率离开低置信区间", 24, WHITE)
    o1 += txt(1482, 526, "保存独立自动报告 v1", 22, NOTE)
    o2 = rect(1454, 607, 362, 185, "#2b211f", 16, stroke="#7a5648", sw=2)
    o2 += txt(1482, 659, "出口 B：转交人类医生", 24, AMBER, 650)
    o2 += txt(1482, 709, "三轮仍低置信 / 冲突保留", 23, WHITE)
    o2 += txt(1482, 751, "医生复核另存 v2（不改 v1）", 22, NOTE)
    g += enter(animate_t, 1.8, o1 + o2)
    g += enter(animate_t, 1.8, arrow(1384, 485, 1450, 474, GREEN, 3))
    g += enter(animate_t, 1.8, arrow(1384, 714, 1450, 700, AMBER, 3))
    return g


def intro_flow(t):
    body = heading(t, "单控制器复核智能体：核心协作与闭环路径", "所有工具受确定性规则驱动，保留状态轨迹，并与 FairCal 校准及 v1/v2 版本严格隔离。")
    body += concise_diagram_svg(t)
    return shell(body, "方案与智能体闭环", 2)


def outro_matrix(t):
    body = heading(t, "651 例五折验证：初评直接完成 535 例", "严格嵌套验证（chosen_5）  /  v1 自动指标与医生模拟操作完全隔离")
    a = txt(106, 420, "初评直接完成 535 例（425 例正确，79.4%）", 30, NOTE, 600)
    a += txt(520, 492, "系统判良性", 28, WHITE, 600, "middle") + txt(843, 492, "系统判恶性", 28, WHITE, 600, "middle")
    grid = ((C_DIR["tn"], C_DIR["fp"]), (C_DIR["fn"], C_DIR["tp"]))
    for i, name in enumerate(("病理良性", "病理恶性")):
        y = 520 + 158 * i
        a += txt(107, y + 84, name, 32, WHITE, 600)
        for j in range(2):
            x = 364 + j * 323
            correct = i == j
            val = grid[i][j]
            a += rect(x, y, 311, 144, "#153b38" if correct else "#352a24", 13)
            a += txt(x + 155, y + 74, val, 60, GREEN if correct else AMBER, 650, "middle", True)
            a += txt(x + 155, y + 116, "正确" if correct else ("恶性漏判" if i else "良性误报"), 24, NOTE, 500, "middle")
    body += enter(t, 0.2, a)
    b = line(1077, 400, 1077, 836, "#2f4858")
    b += txt(1150, 450, "全队列初评判对", 30, NOTE, 600)
    b += txt(1148, 578, f"{CHOSEN['correct']} / {CHOSEN['n']}", 102, GREEN, 650, number=True)
    b += txt(1150, 646, "置信度较低进入补查：116 例", 32, WHITE, 600)
    b += line(1150, 692, 1790, 692, "#29414f")
    b += txt(1150, 752, "直接结束的 107 例恶性病变中，", 28, NOTE)
    b += txt(1150, 804, f"有 {C_DIR['fn']} 例被初评判为良性（漏判）。", 34, AMBER, 600)
    b += txt(1150, 854, "已知局限：需重点改进直接结案阶段的恶性漏检风险。", 24, DIM)
    return shell(body + enter(t, 2.0, b), "主要结果与混淆矩阵", 4)


def outro_retries(t):
    body = heading(t, "116 例低置信病例补查：74 例恢复明确，42 例转交医生", "补查加入全图医学图像特征与外部图库，离开低置信区间后正确率达 75.7%")
    cards = [
        ("恢复明确并自动结束", f"{CHOSEN['exits']} / 116 例", f"明确后判对 {CHOSEN['exit_correct']} 例（75.7%）", GREEN),
        ("补查正向收益与代价", f"纠正 {CHOSEN['fixed']} 例", f"同时改错 {CHOSEN['spoiled']} 例（10 例误判代价）", ACCENT),
        ("三轮仍低置信转交医生", f"{CHOSEN['cap']} 例", "保留冲突与历史记录，交给模拟医生复核", AMBER),
    ]
    for i, (k, val, sub, c) in enumerate(cards):
        x = 104 + i * 580
        g = rect(x, 385, 552, 260, PANEL, 16) + txt(x + 32, 452, k, 28, NOTE, 600)
        g += txt(x + 32, 545, val, 58, c, 650, number=True) + txt(x + 32, 608, sub, 24, WHITE)
        body += enter(t, 0.2 + i * 0.45, g)
    bar = rect(104, 690, 1712, 165, "#102e2e", 16)
    bar += txt(144, 756, "自动结案 609 例（判对 481 例，79.0%）；若把转交人工的 42 例按系统末轮倾向计入，全量判对 505 / 651 例。", 29, WHITE, 600)
    bar += txt(144, 816, "固定复核队列 K=98 独立捕获 33 / 88 例原基线漏判（人工模拟 v2 单独统计）。", 27, NOTE)
    body += enter(t, 4.5, bar)
    return shell(body, "闭环补查流向与收敛", 4)


def outro_compare(t):
    res0, vit0 = SUMMARY["resnet_0"], SUMMARY["vit_0"]
    body = heading(t, "相比单模型基线：判别力更强，临床证据更完整", "DDI 651 例五折同口径对照  /  不仅超越单一工具模型，更贴近实际门诊审核流程")
    header = txt(132, 400, "方案对比", 26, DIM, 600) + txt(560, 400, "整体 AUROC", 26, DIM, 600, "middle")
    header += txt(840, 400, "固定预算漏检捕获 (K=98)", 26, DIM, 600, "middle") + txt(1170, 400, "自动结案准确率", 26, DIM, 600, "middle")
    header += txt(1560, 400, "医生复核证据与流程", 26, DIM, 600, "middle")
    body += enter(t, 0.1, header)
    rows = [
        ("单模型基线：ResNet50", f"{float(res0['auc']):.4f}", f"{res0['captured']} / 88", f"{float(res0['accuracy']):.1%} (初评)", "仅单一概率分，无参照依据", NOTE),
        ("单模型基线：ViT-B/16", f"{float(vit0['auc']):.4f}", f"{vit0['captured']} / 88", f"{float(vit0['accuracy']):.1%} (初评)", "仅单一概率分，无参照依据", ACCENT),
        ("SkinGuard 复核智能体", f"{float(CHOSEN['auc']):.4f}", f"{CHOSEN['captured']} / 88", f"{int(CHOSEN['finished_correct'])/int(CHOSEN['finished']):.1%} (481/609)", "相似病例 + 形态资料 + 闭环转交", GREEN),
    ]
    for i, (name, auc_s, cap_s, acc_s, note, col) in enumerate(rows):
        y = 468 + i * 86
        bg = "#102e2e" if i == 2 else PANEL
        r = rect(104, y - 48, 1712, 74, bg, 12) + txt(132, y - 2, name, 27, WHITE, 650 if i == 2 else 600)
        r += txt(560, y - 2, auc_s, 30, col, 650, "middle", True)
        r += txt(840, y - 2, cap_s, 30, col, 650, "middle", True)
        r += txt(1170, y - 2, acc_s, 28, col, 600, "middle", True)
        r += txt(1560, y - 2, note, 23, WHITE if i == 2 else NOTE, 500, "middle")
        body += enter(t, 0.25 + i * 0.35, r)
    val = rect(104, 712, 1712, 146, "#102431", 16) + rect(104, 712, 8, 146, GREEN, 4)
    val += txt(146, 768, "核心价值：", 30, GREEN, 650)
    val += txt(146, 818, "超越单模型判别力与漏检找回的同时，提供可溯源的相似病例对照、形态核对要点与 v1/v2 交接留痕，助力医生快速复核。", 24, WHITE)
    body += enter(t, 2.2, val)
    return shell(body, "基线对照与临床价值", 5)


def frame(part, t):
    if part == "intro":
        return intro_problem(t) if t < 11.40 else intro_flow(t - 11.40)
    if t < 10.65:
        return outro_matrix(t)
    if t < 23.20:
        return outro_retries(t - 10.65)
    return outro_compare(t - 23.20)


def export_standalone_workflow(page):
    """Export standalone concise dark workflow diagram (SVG + PNG) for submission_v6/project/."""
    DELIVERY.mkdir(parents=True, exist_ok=True)
    svg = intro_flow(10.0)
    (DELIVERY / "workflow.svg").write_text(svg, encoding="utf-8")
    page.evaluate("s => { document.body.innerHTML = s }", svg)
    page.screenshot(path=DELIVERY / "workflow.png")


def render(page, ffmpeg_bin, part, preview):
    out_dir = STUDIO / "graphics"
    out_dir.mkdir(parents=True, exist_ok=True)
    if preview:
        spots = (4, 15) if part == "intro" else (5, 16, 28)
        for t in spots:
            page.evaluate("svg => { document.body.innerHTML = svg }", frame(part, t))
            page.screenshot(path=out_dir / f"{part}_{t}.png")
        return
    dest = out_dir / f"{part}.mp4"
    cmd = [
        ffmpeg_bin, "-loglevel", "error", "-y", "-f", "image2pipe", "-framerate", str(FPS),
        "-vcodec", "mjpeg", "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "12",
        "-pix_fmt", "yuv420p", "-preset", "fast", "-threads", "5", str(dest),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    prev = None
    data = None
    try:
        n_frames = round(DURATIONS[part] * FPS)
        for i in range(n_frames):
            svg = frame(part, i / FPS)
            if svg != prev:
                page.evaluate("svg => { document.body.innerHTML = svg }", svg)
                data = page.screenshot(type="jpeg", quality=96)
                prev = svg
            proc.stdin.write(data)
    finally:
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Failed rendering {part}.mp4")
    print(f"Rendered {dest.name}: {dest.stat().st_size} bytes", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--ffmpeg", default=os.environ.get("SKINGUARD_FFMPEG", "ffmpeg"))
    opt = ap.parse_args()
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-background-networking"])
        page = browser.new_page(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1)
        page.route("**/*", lambda route: route.abort())
        page.set_content('<!doctype html><meta charset=utf-8><style>body{margin:0;background:#080f17;overflow:hidden}svg{display:block}</style>')
        export_standalone_workflow(page)
        for part in ("intro", "outro"):
            render(page, opt.ffmpeg, part, opt.preview)
        browser.close()


if __name__ == "__main__":
    main()
