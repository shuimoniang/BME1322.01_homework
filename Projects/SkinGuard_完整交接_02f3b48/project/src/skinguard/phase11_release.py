"""Publish aggregate research results after offline verification. No individual records are released."""

import shutil
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from filelock import FileLock

from .phase11_archive import seal
from .phase11_benchmark import load_snapshots, queue
from .phase11_data import (
    GROUPS,
    METADATA_SHA,
    PROJECT,
    WORK,
    digest,
    read_json,
    save_json,
)
from .phase11_evaluation import cost, report
from .phase11_fit import FUS, KNN, LOCAL, MAIN, NUM, RAG, RAW, SEL
from .phase11_injection import summarize
from .phase11_metrics import CV, revealed
from .phase11_transport import INTERVAL, JUDGE_LIMIT, LIMIT, P0_LIMIT, Ledger

PUBLIC = PROJECT / "phase11"
BATCHES = [("cv_metrics", CV), ("holdout_metrics", ["test90"])]
NAMES = {
    NUM: "视觉堆叠",
    KNN: "视觉堆叠 + kNN",
    LOCAL: "视觉堆叠 + FairCal",
    RAG: "VLM Case-RAG",
    FUS: "固定融合",
    MAIN: "固定融合 + FairCal",
    SEL: "选择性路由（模拟）",
    RAW: "ResNet50 原图",
    "ViT_Raw_P0": "ViT 原图",
    "Equal_Heads": "四头概率均值",
    "Fusion_SoftGate_pDark": "SoftGate",
}


def checked_export(mode, folder, names):
    src = WORK / mode / folder
    manifest = read_json(src / "manifest.json")
    snaps = load_snapshots(mode, names)
    if (
        manifest["runs"] != [s["run_id"] for s in snaps]
        or manifest["metadata_sha"] != METADATA_SHA
        or manifest["mode"] != mode
        or manifest["b"] != 2000
        or any(digest((src / name).read_bytes()) != sha for name, sha in manifest["files"].items())
    ):
        raise ValueError("Stale or mismatched sealed results")
    stamp = read_json(src / "plot_receipt.json")
    if stamp != {n: digest((src / n).read_bytes()) for n in ("manifest.json", "locked_comparison.png")}:
        raise ValueError("Plot belongs to a different metrics release")
    df = revealed(snaps)
    if len(df) != manifest["n"]:
        raise ValueError("Incomplete evaluation")
    summary = pd.read_csv(src / "summary.csv").set_index("arm")
    for arm in summary.index:
        for s in snaps:
            lock = s["lock"]
            rows = s["rows"]
            n = sum(r["initial_negative"] for r in rows)
            k = (n + (4 if names == ["test90"] else 0)) // 5
            chosen = queue(rows, arm, k)
            if len(set(chosen)) != k or k != lock["k"] or n != lock["n_neg"]:
                raise ValueError("Queue budget drift")
            f, c, d = (set(lock[k]) for k in ("fit_indices", "cal_indices", "dev_indices"))
            e = {r["id"] for r in rows}
            if len(f | c | d | e) != sum(map(len, (f, c, d, e))) or len(f | c | d | e) != 651:
                raise ValueError("Partition overlap")
            for r in rows:
                if (
                    not set(r["refs"]) <= f
                    or len(set(r["refs"])) != 4
                    or r["selected"][arm] != (r["id"] in chosen)
                    or r["positive"][arm] != (r["score"][arm] >= lock["op"][arm]["threshold"])
                    or r["initial_negative"] == r["positive"][RAW]
                ):
                    raise ValueError("Prediction inconsistent with the lock")
        p = df["positive_" + arm]
        y = df.y.astype(bool)
        chosen = df["selected_" + arm]
        comparison = dict(
            tp=(p & y).sum(),
            tn=(~p & ~y).sum(),
            fp=(p & ~y).sum(),
            fn=(~p & y).sum(),
            initial_negative=df.initial_negative.sum(),
            initial_fn=(df.initial_negative & y).sum(),
            k=chosen.sum(),
            captured_fn=(chosen & y).sum(),
        )
        if any(int(summary.at[arm, k]) != int(n) for k, n in comparison.items()):
            raise ValueError("Count drift")
    return snaps, summary, df


def hypotheses(df):
    x = df.loc[MAIN]

    def delta(arm, key):
        return float(x[key] - df.at[arm, key])

    numeric = {name: delta(NUM, name) for name in ("gap", "worst", "auroc", "sensitivity", "specificity")}
    cal = {name: delta(FUS, name) for name in ("worst", "gap", "captured_fn", "brier")}
    a, b = int(delta(NUM, "captured_fn")), int(delta(KNN, "captured_fn"))
    net = int(delta(SEL, "captured_fn"))
    saving = 1 - df.at[SEL, "nominal_calls"] / x["nominal_calls"]
    return {
        "H1": dict(vs_numeric=a, vs_knn=b, passed=a >= 3 and b >= 1),
        "H2": dict(
            **numeric,
            passed=bool(
                numeric["gap"] <= -0.02 + 1.0e-12
                and numeric["worst"] >= 0
                and numeric["auroc"] >= -0.01 - 1.0e-12
                and numeric["sensitivity"] >= -0.02 - 1.0e-12
                and numeric["specificity"] >= -0.02 - 1.0e-12
            ),
        ),
        "H3": dict(
            **cal,
            passed=bool(
                cal["worst"] >= 0.02 - 1.0e-12
                and cal["gap"] <= 0.01 + 1.0e-12
                and cal["captured_fn"] >= 0
                and cal["brier"] <= 0.01 + 1.0e-12
            ),
        ),
        "H4": dict(
            full_minus_selective=net,
            passed=net >= 1,
            nominal_saving=float(saving),
            selective_candidate=bool(saving >= 0.4 and net <= 1),
        ),
    }


def timing(*, pilot=False):
    """The wait policy is recorded per attempt, including changes made during collection."""
    ledger = Ledger()
    with closing(sqlite3.connect(ledger.path.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            "SELECT seq,stage,started,ended,wait_until,status,model FROM attempts ORDER BY seq"
        ).fetchall()
        boundary = db.execute("SELECT count(*) FROM unresolved").fetchone()[0]
        failures = dict(db.execute("SELECT class,count(*) FROM errors GROUP BY class").fetchall())
    if not rows or any(row[3] is None for row in rows):
        raise ValueError("Incomplete ledger")
    intervals = [curr[2] - prev[2] for prev, curr in zip(rows, rows[1:])]
    violations = sum(curr[2] + 1.0e-6 < prev[4] or curr[2] < prev[3] for prev, curr in zip(rows, rows[1:]))
    stage = Counter(row[1] for row in rows)
    if (
        violations
        or len(rows) > LIMIT
        or stage["p0"] > P0_LIMIT
        or (not stage["judge"] and not pilot)
        or (pilot and (stage["p0"] != P0_LIMIT or stage["judge"] > JUDGE_LIMIT))
        or min(intervals, default=0) < 3.0
        or boundary
    ):
        raise ValueError("The request ledger does not support a complete run")
    first_judge = min((r[0] for r in rows if r[1] == "judge"), default=len(rows) + 1)
    judge_starts = [r[2] for r in rows if r[1] == "judge"]
    judge_min = min((b - a for a, b in zip(judge_starts, judge_starts[1:])), default=None)
    if pilot and judge_min is not None and judge_min < INTERVAL - 1e-6:
        raise ValueError("Pilot request cadence violation")
    if any(r[1] == "p0" and r[0] > first_judge for r in rows):
        raise ValueError("A new base request followed a judge decision")
    return dict(
        physical=len(rows),
        limit=LIMIT,
        interval_min=min(intervals),
        observed_seconds=rows[-1][3] - rows[0][2],
        interval_violations=violations,
        status_counts=dict(Counter(row[5] for row in rows)),
        known_error_types=failures,
        served=sorted({r[6] for r in rows if r[5] == "ok"}),
        logical_base=2 * 651 * (1 if pilot else 6),
        judge_min_seconds=judge_min,
        base=cost(ledger, "p0"),
        judge=cost(ledger, "judge"),
    )


def locked_parameters(snaps):
    records = []
    for s in snaps:
        lock = s["lock"]
        for arm, op in lock["op"].items():
            row = dict(
                fold=lock["fold"],
                arm=arm,
                F=len(lock["fit_indices"]),
                C=len(lock["cal_indices"]),
                D=len(lock["dev_indices"]),
                E=len(s["rows"]),
                **op,
            )
            if op["spec"] < 0.8 or op["tn"] + op["fp"] + op["fn"] + op["tp"] != row["D"]:
                raise ValueError("Development threshold is not feasible")
            if arm in lock["cal"]:
                for g in GROUPS:
                    z = lock["cal"][arm]
                    row.update(
                        {
                            f"benign_{g}": z["counts"][g],
                            f"offset_{g}": z["delta"][g],
                            f"below_min_{g}": g in z["small"],
                        }
                    )
            records.append(row)
    return pd.DataFrame(records)


def percent(v):
    return "N/A" if v is None or not np.isfinite(v) else f"{100 * v:.1f}%"


def decimal(v):
    return "N/A" if v is None or not np.isfinite(v) else f"{v:.3f}"


def examples(mode, cohorts):
    lines = [
        "# 示例病例核对表",
        "",
        "仅供获准本地核查。所有比较都在相同运行、批次和模型尺度内完成。分类门槛和复核名额分开判断。",
        "",
    ]
    for folder, (snaps, _, df) in cohorts.items():
        for did in (13, 67):
            matches = df.loc[df.DDI_ID == did]
            if matches.empty:
                lines += [f"- {folder} 未纳入 DDI_{did}。"]
                continue
            row = matches.iloc[0]
            main = row["main"]
            lines += [
                f"## {folder} · {row.fold} · DDI_{did}",
                "",
                f"运行摘要 `{row.run_id}`",
                "",
                "| 模型 | 原尺度分数 | 同臂锁定阈值 | 概率 | 阈值阳性 | 入选 K |",
                "|---|---:|---:|---:|---|---|",
            ]
            arms = [RAW, NUM, KNN] + ([RAG, FUS] if mode == "full" else []) + [main]
            for arm in arms:
                lines.append(
                    f"| {arm} | {row['score_' + arm]:+.8f} | {row['threshold_' + arm]:+.8f} | "
                    f"{row['prob_' + arm]:.6f} | {bool(row['positive_' + arm])} | {bool(row['selected_' + arm])} |"
                )
            rank = (
                f"主模型阴性池名次为 {int(row['rank'])}"
                if row.initial_negative
                else "初筛为阳性，不在阴性池内"
            )
            lines += [
                "",
                f"{rank}。估计组 {row.est}。仅在评估阶段联结的真实肤色组为 "
                f"{row.skin}，恶性标签为 {int(row.y)}。低相似度告警为 {bool(row.ood_warning)}。",
                "",
            ]
    (WORK / mode / "casebook.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def test_counts(path):
    suite = ElementTree.parse(path).getroot()
    total = Counter()
    for node in suite.iter("testsuite"):
        total.update({k: int(node.attrib.get(k, 0)) for k in ("tests", "skipped", "failures", "errors")})
    total["passed"] = total["tests"] - total["skipped"] - total["failures"] - total["errors"]
    if total["failures"] or total["errors"] or total["passed"] <= 0:
        raise ValueError("Tests have not passed")
    return dict(total)


def table(summary):
    lines = [
        "| 方法 | 捕获 / 初筛漏检 | Precision@K | AUROC | AP | 灵敏度 | 特异度 | 最低组 | 组间极差 | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, title in NAMES.items():
        if key not in summary.index:
            continue
        s = summary.loc[key]
        lines.append(
            f"| {title} | {int(s.captured_fn)}/{int(s.initial_fn)} | {percent(s.precision_at_k)} "
            f"| {decimal(s.auroc)} | {decimal(s.ap)} | {percent(s.sensitivity)} | {percent(s.specificity)} "
            f"| {percent(s.worst)} | {percent(s.gap)} | {decimal(s.brier)} |"
        )
    return lines


def outcome(x):
    return "达到" if x else "未达到"


def decisions_text(data):
    a = data["A"]
    q = a["fixed"]
    w = data["workload"]["a"]["total"]
    lines = [
        f"灰区共 {a['gray']} 张。A 组完成 {a['rounds']} 轮补查。{q['at_1']} 张第一轮离带，"
        f"{q['at_2']} 张第二轮离带，{a['persistent']} 张持续留在带内，{a['unknown']} 张结局未知。"
        f"同流程去掉新增相似度后，仍有 {a['null']['exits']} 张离带。",
        "",
        f"按对应轮在开发集锁定的分类阈值，离带的 {q['exits']} 张里，{q['exit_errors']} 张分类错误，"
        f"其中 {q['exit_fn']} 张为假阴性。比较全体已知轨迹的起点和最后一次观察，"
        f"有 {q['corrected']} 张由错变对、{q['worsened']} 张由对变错。",
        "",
        f"A 组提出 {w['requests']} 个复核请求，其中 {w['request_S']} 个已在固定名单中，"
        f"在初筛阳性、固定名单和异常工单之外净增 {w['net_requests']} 个。",
    ]
    if "B" not in data:
        return lines
    b = data["B"]
    c = b["llm"]
    u = data["workload"]["b"]["total"]
    lines += [
        "",
        f"B 组有 {b['b_valid']}/{b['gray']} 张有效，完整配对 {b['complete_pairs']} 张。"
        f"判别目标是 A 组是否持续留在灰区，配对基率 {percent(c['base_rate'])}。"
        f"只有在上限前主动转交才算预测为阳性。",
        "",
        "| 同组轨迹策略 | 提前转交 | TP | FP | FN | TN | 精确率 | 召回率 | F1 | 省下的补查轮数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, name in [
        ("never", "固定迭代"),
        ("always", "全部直接转交"),
        ("closest", "等额靠近中心优先"),
        ("llm", "校内 LLM"),
    ]:
        p = b[key]
        lines.append(
            f"| {name} | {p['early']} | {p['tp']} | {p['fp']} | {p['fn']} | {p['tn']} | "
            f"{percent(p['precision'])} | {percent(p['recall'])} | {decimal(p['f1'])} | "
            f"{p['saved_rounds']}/{p['rounds_A']} |"
        )
    rand = b["random"]
    op = b["operational"]
    if data.get("scope") == "pilot_cv1":
        assessment = (
            f"试点对照预设条件**{outcome(b['gate']['descriptive_criteria_met'])}**，正式验收不适用。"
        )
    else:
        assessment = f"工程候选标准**{outcome(b['gate']['candidate'])}**。"
    exit_summary = (
        f"{op['exit_errors']}/{op['exits']} 张分类错误，其中 {op['exit_fn']} 张为假阴性。"
        if op["exits"]
        else "无离带记录，离带错误率不可估计。"
    )
    lines += [
        "",
        f"按折和决策时刻匹配的中心规则缺额为 {b['closest']['deficit']}。"
        f"等额随机策略 {rand['reps']} 次中，{rand['fully_matched']} 次完全匹配，平均 TP 为 "
        f"{rand['tp']['mean']:.2f}。随机结果只描述策略基线。",
        "",
        f"LLM 的提前转交中有 {c['fp']} 张本可离带。漏掉的 {c['fn']} 张持续灰区图像仍由上限兜底。"
        f"B 组{exit_summary}",
        "",
        f"B 组提交 {u['requests']} 个复核请求，{u['request_S']} 个与原名单重合。净增 {u['net_requests']} 个。"
        f"需额外处置的异常有 {u['X']} 个。全部警告有 {u['W']} 个，警告本身不加名额。"
        f"若安全工单和主动请求优先共享 K，原名单将有 {u['shared_displaced_S']} 张被挤出，"
        f"未能安排的安全工单和请求分别为 {u['shared_exception_backlog']} 和 {u['shared_request_backlog']}。"
        "该情景单列，原自动名单保持冻结。",
        "",
        f"{assessment}同人数简单规则差值为 "
        f"{c['tp'] - b['closest']['tp']:+d} 张，补查轮数降幅 {percent(c['saved_fraction'])}，"
        f"额外提前转交占比 {percent(c['extra_rate'])}。要求精确率 ≥80%、召回率 ≥50%、"
        "补查降幅 ≥20%、额外转交 ≤10%，且在完整覆盖和匹配预算下比简单规则至少多识别 1 张。",
        "",
        f"控制器对应 {data['judge']['physical_attempts']} 次实际请求。"
        f"按缓存向量与预取知识的配对回放，少做的本地计算约 {b['projected_replay_ms_prefetched']:.1f} 毫秒。"
        f"模型请求记录占用 {data['judge']['transport_seconds']:.2f} 秒，不含调用间等待。"
        "两套策略都预先完成相同的初始 VLM 取证，省下的 VLM 请求为 0。"
        "原始试验实际执行了双臂，省下的轮数是部署情景估计。",
    ]
    return lines


def research_goals(h):
    a, b, c, d = (h[k] for k in ("H1", "H2", "H3", "H4"))
    return [
        "## 对照事先约定的四个目标",
        "",
        f"1. **固定预算捕获，{outcome(a['passed'])}。** 全量融合加 FairCal 相对视觉堆叠净增 "
        f"{a['vs_numeric']:+d} 张，相对加 kNN 净增 {a['vs_knn']:+d} 张。要求分别至少增加 3、1 张。",
        f"2. **整体和组间联合目标，{outcome(b['passed'])}。** 相对视觉堆叠，灵敏度极差变化 "
        f"{b['gap'] * 100:+.2f} 个百分点，最低组 {b['worst'] * 100:+.2f} 个百分点，AUROC {b['auroc']:+.4f}，"
        f"总体灵敏度和特异度分别变化 {b['sensitivity'] * 100:+.2f} 和 {b['specificity'] * 100:+.2f} 个百分点。"
        "要求极差缩小至少 2 个百分点、最低组不降、AUROC 降幅不超过 0.01，灵敏度和特异度降幅均不超过 2 个百分点。",
        f"3. **FairCal 单独贡献，{outcome(c['passed'])}。** 相对未校正融合，最低组变化 "
        f"{c['worst'] * 100:+.2f} 个百分点、极差变化 {c['gap'] * 100:+.2f} 个百分点、捕获变化 "
        f"{int(c['captured_fn']):+d} 张、Brier 变化 {c['brier']:+.4f}。"
        "要求最低组至少提高 2 个百分点、极差扩大不超过 1 个百分点、捕获不减、Brier 增幅不超过 0.01。",
        f"4. **全量取证的捕获优势，{outcome(d['passed'])}。** 相对指定选择性路由净增 "
        f"{d['full_minus_selective']:+d} 张。选择性路由模拟减少 {percent(d['nominal_saving'])} 的请求，"
        f"节约型候选门槛{outcome(d['selective_candidate'])}。两项分别要求全量至少多捕获 1 张，以及"
        "选择性少调用至少 40% 且至多少捕获 1 张。其他智能体策略不能由这个对照判定。",
    ]


def protocols():
    return [
        "## 读数方法与边界",
        "",
        "1. 研究对象为 DDI 的 651 张图像。外层五折各有独立训练、校正、阈值开发和评估样本。"
        "单独列出同源 Test-90，不把它当作额外 90 个独立样本。按图像划分，无法据此保证患者独立。",
        "2. 初筛 ResNet50 的阈值在开发集锁定。初筛阴性按主模型排序，五批各向下取 20% 的复核名额。"
        "Test-90 单批向上取整。捕获表示初筛漏检进入候选名单，不计作医生已纠正的诊断。",
        "3. 训练组之外的 C 只用于 FairCal 良性分位数偏移，D 只用于锁定阈值。"
        "划分与最终评估可以使用标注肤色，预测只用图像估计组。"
        "灵敏度和特异度汇总混淆计数，AUROC、AP 在折内计算后按样本量加权。"
        "开发特异度 ≥80% 不保证在评估集同样达到。区间来自固定模型上的折内配对图像重采样。",
        "4. 灰区中心是各批第 K 名的概率。按离中心的距离选取阴性池中最近的 20%（向上取整），"
        "实际中心和宽度随批次锁定。新增两轮各取训练库中未用过的 2 阳 2 阴参照。"
        "病例图像与通用文字卡来源不同。只有冻结模型的新增相似度进入风险计算。"
        "离带不保证判断正确，持续不确定也不能替代病理或真实医生的复核需求。",
        "5. 本研究是课程原型的回顾性评价。医学知识卡不能改分。"
        "证据完整性修复只产生新版本。任何手工处理后的输出都不能回写自动评分。",
    ]


def render_release(mode, dst):
    """Only copy verified aggregates. No filenames, sample IDs, labels per image, or feedback text."""
    full = mode == "full"
    tests = test_counts(WORK / "pytest_stage2.xml")
    dst.mkdir(parents=True, exist_ok=False)
    cohorts = {folder: checked_export(mode, folder, names) for folder, names in BATCHES}
    examples(mode, cohorts)
    meta = dict(
        mode=mode,
        metadata_sha=METADATA_SHA,
        tests=tests,
        folds={},
        python=sys.version.split()[0],
        packages={
            p: version(p)
            for p in (
                "numpy",
                "pandas",
                "scipy",
                "scikit-learn",
                "torch",
                "torchvision",
                "Pillow",
                "httpx",
                "filelock",
                "fastapi",
            )
        },
    )
    lines = [
        "# SkinGuard | " + ("严格多模态验证与有限轮次决策" if full else "独立纯视觉对照"),
        "",
        "本文按已封存的自动结果计算。病例级示例与人工历史仅保留在授权的本地目录。",
        "",
    ]
    if not full:
        lines += ["本分支未使用 VLM 分数，也未调用 LLM 决策。下面的灰区轨迹是纯视觉补查对照。", ""]
    for folder, names in BATCHES:
        snaps, summary, df = cohorts[folder]
        src = WORK / mode / folder
        out = dst / folder
        out.mkdir(exist_ok=True, parents=True)
        for filename in (
            "summary.csv",
            "skin_groups.csv",
            "tone_confusion.csv",
            "folds.csv",
            "paired_uncertainty.json",
            "locked_comparison.png",
        ):
            shutil.copyfile(src / filename, out / filename)
        paired = pd.read_csv(src / "paired.csv")
        paired.drop(columns=["gained_ids", "lost_ids"]).to_csv(out / "paired.csv", index=False)
        if full:
            route = read_json(src / "random_route.json")
            route.pop("hits")
            save_json(out / "random_route.json", route)
        locked_parameters(snaps).to_csv(out / "locks.csv", index=False)
        decision = read_json(src / ("paired_decision.json" if full else "fixed_decision.json"))
        recomputed = report(mode, held=len(names) == 1, judge=full, verify_only=True)
        if recomputed != decision or decision["incomplete_snapshot"]:
            raise ValueError("Decision files do not correspond to the evaluated cohort")
        save_json(out / "decisions.json", decision)
        main = MAIN if full else LOCAL
        s = summary.loc[main]
        meta["folds"][folder] = [x["run_id"] for x in snaps]
        title = "五折分批主比较" if len(names) > 1 else "Test-90 单批复核"
        lines += [
            f"## {title}",
            "",
            f"{len(df)} 张图像中有 {int(s.malignant)} 张恶性。"
            f"共同初筛阴性池为 {int(s.initial_negative)} 张，含 {int(s.initial_fn)} 张漏检。"
            f"额外复核名额 K = {int(s.k)}。",
            "",
            *table(summary),
            "",
            f"![固定人力预算与各肤色组锁阈值结果]({folder}/locked_comparison.png)",
            "",
        ]
        if len(names) > 1:
            for other in (NUM, KNN):
                contrast = paired[(paired.comparison == other) & (paired.scope == "locked")].iloc[0]
                ci = read_json(src / "paired_uncertainty.json")[f"{main}-vs-{other}"]["hits"]
                lo, hi = ci["ci95"]
                lines += [
                    f"与{NAMES[other]}相比，{NAMES[main]} 共同捕获 {int(contrast.common)} 张，"
                    f"新增 {int(contrast.gained)} 张、失去 {int(contrast.lost)} 张。"
                    f"净差 {int(contrast.net):+d} 张，图像级条件 95% 区间 [{lo:.1f}, {hi:.1f}]。",
                    "",
                ]
            pooled = paired[(paired.comparison == NUM) & (paired.scope == "pooled_exploratory")].iloc[0]
            lines += [
                f"探索性全队列合并采用 K = {int(pooled.k)}，{NAMES[main]} 捕获 "
                f"{int(pooled.main_hits)} 张，视觉堆叠捕获 {int(pooled.other_hits)} 张。"
                "跨折分数尺度未必可比，此结果不改变分批判据。",
                "",
            ]
            if full:
                meta["hypotheses"] = hypotheses(summary)
                lines += research_goals(meta["hypotheses"]) + [
                    "",
                    f"同调用量随机路由模拟 {route['reps']} 次，捕获均值 {route['mean']:.2f} 张。"
                    "选择性和随机路由均重用全量取证数据，不能据此声称实付费用已下降。",
                    "",
                ]
        lines += [
            "### 灰区轨迹",
            "",
            *decisions_text(decision),
            "",
            f"[分组表]({folder}/skin_groups.csv) · [逐折工作点与校正量]({folder}/locks.csv) · "
            f"[配对区间]({folder}/paired_uncertainty.json) · [两轮成本和分母]({folder}/decisions.json)",
            "",
        ]
    if full:
        meta["audit"] = audit = read_json(WORK / "full" / "audit" / "summary.json")
        meta["transport"] = logged = timing()
        obs = read_json(WORK / "full" / "audit" / "observations.json")
        exp = read_json(WORK / "full" / "audit" / "expected.json")
        if (
            not audit["passed"]
            or audit["runs"] != meta["folds"]["cv_metrics"]
            or audit["observations_sha"] != seal(obs)
            or audit["expected_sha"] != seal(exp)
            or any(audit[k] != v for k, v in summarize(obs).items())
        ):
            raise ValueError("Unverified controlled audit")
        lines += [
            "## 独立审计与纠错",
            "",
            f"对 100 个单故障副本，正确检出 {audit['tp']} 个并验证恢复 {audit['restored']} 个。"
            f"100 个正常对照中，误报 {audit['normal_fp']} 个，误改 {audit['normal_modified']} 个。"
            f"v1 覆写 {audit['v1_overwritten']} 个。自动表前后摘要一致为 {audit['automatic_unchanged']}。",
            "",
            "| 预设缺陷 | 正确检出 / 20 | 原件恢复 / 20 |",
            "|---|---:|---:|",
        ]
        for k, label in [
            ("target_identity", "目标身份错误"),
            ("duplicate_ref", "重复参照"),
            ("foreign_ref", "库外参照"),
            ("ab_missing", "双向证据不完整"),
            ("report_mismatch", "报告引用矛盾"),
        ]:
            lines.append(f"| {label} | {audit['detected'][k]} | {audit['repaired'][k]} |")
        lines += [
            "",
            "操作员确认均为模拟反馈。恢复使用可信档案与本地定向重算，新增在线修复请求为 0。"
            "30 份自然核查材料待两名组员独立核对，不能报告自然缺陷召回率或医生用时。",
            "",
            "## 真实请求与运行代价",
            "",
            f"实体尝试 {logged['physical']}/{logged['limit']} 次，含所有失败与重发。"
            f"累计历时 {logged['observed_seconds'] / 3600:.2f} 小时，"
            f"最短账本起始间隔 {logged['interval_min']:.3f} 秒，退避与串行违规 {logged['interval_violations']} 次。",
            "",
            "| 阶段 | 物理尝试 | 已知 token | 用量不明次数 | 请求 P50 / P95（毫秒） |",
            "|---|---:|---:|---:|---:|",
        ]
        for k, t in [("base", "图像取证"), ("judge", "摘要控制器")]:
            z = logged[k]
            p50, p95 = z["latency_ms_p50_p95"]
            lines.append(
                f"| {t} | {z['physical_attempts']} | {z['total_tokens']} | {z['missing_usage']} | {p50:.0f} / {p95:.0f} |"
            )
        lines += [
            "",
            "接口未提供可验证的货币费用。token 为有回执部分的合计，失败尝试的未知用量不计为零。",
            "",
        ]
    lines += protocols() + [
        "",
        "## 工程回归",
        "",
        f"通过 {tests['passed']} 项，失败 {tests['failures']} 项，错误 {tests['errors']} 项，"
        f"跳过 {tests['skipped']} 项。跳过原因见本地 JUnit 报告。",
        "",
        "[冻结协议](../../docs/phase11_protocol.md) · [复现说明](../../docs/phase11_reproduction.md) · "
        "[结果与运行环境](release.json)",
        "",
    ]
    (dst / "report.md").write_text("\n".join(lines), encoding="utf8")
    meta["artifacts"] = {
        str(p.relative_to(dst).as_posix()): digest(p.read_bytes())
        for p in sorted(dst.rglob("*"))
        if p.is_file() and p.name != "release.json"
    }
    save_json(dst / "release.json", meta)
    return meta


def allowlist(mode):
    tables = {
        "summary.csv",
        "skin_groups.csv",
        "tone_confusion.csv",
        "folds.csv",
        "locks.csv",
        "paired_uncertainty.json",
        "locked_comparison.png",
        "paired.csv",
        "decisions.json",
    }
    if mode in ("full", "pilot_cv1"):
        tables.add("random_route.json")
    if mode == "pilot_cv1":
        return tables | {"report.md", "release.json", "audit.json"}
    return {"report.md", "release.json"} | {f"{folder}/{f}" for folder, _ in BATCHES for f in tables}


def check_layout(root, mode):
    if root.is_symlink():
        raise ValueError("Release destination cannot be redirected")
    if not root.exists():
        return
    paths = list(root.rglob("*"))
    observed = {p.relative_to(root).as_posix() for p in paths if p.is_file()}
    dirs = {p.relative_to(root).as_posix() for p in paths if p.is_dir()}
    if (
        observed != allowlist(mode)
        or dirs != (set() if mode == "pilot_cv1" else {f for f, _ in BATCHES})
        or any(p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction()) for p in paths)
    ):
        raise ValueError("Unexpected release layout. Preserve and inspect extra or missing files first.")


def publish(mode):
    """Validate into an empty private directory before swapping the aggregate bundle."""
    if mode not in ("local", "full"):
        raise ValueError("Invalid model scope")
    return checked_bundle(mode, render_release)


def checked_bundle(mode, renderer):
    if mode not in ("local", "full", "pilot_cv1"):
        raise ValueError("Invalid release scope")
    PUBLIC.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    base = PUBLIC.resolve()
    private = WORK.resolve()
    if base.parent != PROJECT.resolve() or private.parent.parent != PROJECT.resolve():
        raise ValueError("Release directories must remain within the project")
    dst = base / mode
    with (
        FileLock(str(private / ("publish-" + mode + ".lock")), timeout=0),
        TemporaryDirectory(dir=private) as tmp,
    ):
        check_layout(dst, mode)
        stage = Path(tmp).resolve() / mode
        previous = private / ("previous-" + mode + "-" + uuid4().hex)
        if (
            stage.parent.parent != private
            or dst.resolve().parent != base
            or previous.resolve().parent != private
        ):
            raise ValueError("Unexpected staging destination")
        meta = renderer(mode, stage)
        check_layout(stage, mode)
        check_layout(dst, mode)
        if dst.exists():
            dst.rename(previous)
        try:
            stage.rename(dst)
        except BaseException:
            if previous.exists() and not dst.exists():
                previous.rename(dst)
            raise
    print(dst / "report.md", seal(meta))
    return meta
