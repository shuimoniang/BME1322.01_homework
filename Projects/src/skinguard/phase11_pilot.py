"""Single outer-fold aggregate release. No online operations or extensions of the cohort."""

import shutil
from collections import Counter
from contextlib import closing

import pandas as pd

from .phase11_archive import build_archives, seal
from .phase11_benchmark import load_snapshots
from .phase11_data import WORK, digest, read_json, save_json
from .phase11_evaluation import collect_pairs, cost, report
from .phase11_fit import MAIN, NUM, FUS, SEL, KNN
from .phase11_injection import controlled, summarize
from .phase11_metrics import export
from .phase11_release import (
    NAMES,
    checked_bundle,
    checked_export,
    decisions_text,
    examples,
    locked_parameters,
    percent,
    table,
    test_counts,
    timing,
)
from .phase11_transport import Ledger


def account(decision):
    transport = timing(pilot=True)
    keys = {k for r in read_json(WORK / "cv1" / "signals.json").values() for k in r["keys"]}
    with closing(Ledger()) as ledger, closing(ledger.db()) as db:
        used = {r[0] for r in db.execute("SELECT key FROM attempts WHERE stage='judge'")}
        allowed = {r[0] for r in db.execute("SELECT key FROM pilot_prefixes")}
        prefix = cost(ledger, "p0", keys)
    if (
        not used <= allowed
        or len(allowed) > 44
        or len(keys) != 1302
        or prefix["status"].get("ok") != 1302
        or decision["judge"]["physical_attempts"] != transport["judge"]["physical_attempts"]
    ):
        raise ValueError("Receipts differ from the selected cohort")
    transport.update(
        cohort_attempts=prefix,
        outside_cohort_attempts=transport["base"]["physical_attempts"] - prefix["physical_attempts"],
        judge_limit=44,
        new_image_attempts=0,
    )
    return transport


def verify_audit(audit, run):
    folder = WORK / "full" / "pilot_audit"
    obs = read_json(folder / "observations.json")
    recomputed = summarize(obs)
    if (
        audit["runs"] != [run]
        or audit["passed"] is not None
        or not audit["automatic_unchanged"]
        or audit["observations_sha"] != seal(obs)
        or audit["expected_sha"] != seal(read_json(folder / "expected.json"))
        or any(audit[k] != v for k, v in recomputed.items() if k not in ("passed", "natural_assigned"))
        or Counter(r["kind"] for r in obs if r["kind"]) != audit["per_fault"]
    ):
        raise ValueError("Unverified pilot audit")


def posthoc(pairs):
    """Describe observed behavior only. No new gate, tuning, or controller actions."""
    valid = [p for p in pairs if p["Y"] is not None and p["b"]["early"] is not None]
    counter = Counter()
    for q in valid:
        initial = q["b"]["history"][0]
        conflict = initial["conflict"] is True
        acts = q["b"]["actions"]
        counter["initial_conflict"] += conflict
        counter["conflict_rule_same_path"] += bool(acts) and all(
            a["action"] == ("refer" if i == 0 and conflict else "continue") for i, a in enumerate(acts)
        )
        counter["early_reason_conflict"] += bool(q["b"]["early"]) and acts[-1]["reason"] == "conflict"
        counter["after_update"] += len(acts) > 1
        counter["after_update_refer"] += len(acts) > 1 and acts[1]["action"] == "refer"
        extra = q["b"]["early"] and not q["Y"]
        counter["early_exit_wrong"] += bool(extra and q["a"]["history"][-1]["positive"] != q["truth"])
        counter["early_exit_in_K"] += bool(extra and q["row"]["selected"][q["row"]["main"]])
    return dict(post_hoc=True, n=len(valid), **counter)


def describe(summary, decision, audit, transport, tests, intervals, behavior):
    a, b, version = decision["A"], decision["B"], decision["versions"][0]
    judge = transport["judge"]
    ci = b["ci"]
    s = summary.loc[MAIN]
    llm, simple = b["llm"], b["closest"]
    c, w = version["center"], version["width"]
    if b["complete_pairs"] != a["gray"] or decision["incomplete_snapshot"]:
        conclusion = "配对数据未齐，提前转交的价值仍未确定。以下结果按实际可用分母报告。"
    elif llm["tp"] <= simple["tp"] and not simple["deficit"]:
        conclusion = "本折没有证据支持将 LLM 设为默认分诊步骤。同等提前转交人数和时点下，简单规则至少识别了同样多的持续灰区病例。"
    else:
        conclusion = "单折样本只能估计本批次的策略差异，无法确认 LLM 的普遍收益。"
    lines = [
        "# SkinGuard 灰区提前转人工试点",
        "",
        f"**{conclusion}**",
        "",
        "图像采集缩减时只有第一个外折完成，故按完成顺序取该折。使用同一批图像做两组对照，所有标签在自动结果与决策轨迹封存后才用于计分。"
        "其余四折和 Test-90 的多模态比较未完成，H1–H4 不作正式判定。另见[纯视觉五折和留出结果](../local/report.md)。",
        "",
        "## 提前转交是否有用",
        "",
        f"共 {int(s.initial_negative)} 张初筛阴性。灰区取离第 {int(s.k)} 名最近的 {a['gray']} 张，中心 {c:.5f}，"
        f"半宽 {w:.5f}，范围 [{c - w:.5f}, {c + w:.5f}]。这是复核排序的边界，独立于开发集锁定的阳性阈值。",
        "",
        "起始参照为 2 阳 2 阴，每轮再取 2 阳 2 阴，最多两轮。冻结模型使用新增相似度。医学知识只补充证据和解释。"
        "B 组只能看到当轮已有的摘要，不能改分。提前交人预测的是 A 组在上限时仍未离开灰区。"
        "无法据此判断医生实际会如何决策。",
        "",
        *decisions_text(decision),
        "",
        f"各时点的提前转交数为 {llm['early_by_time'][0]}、{llm['early_by_time'][1]}。"
        f"在 {a['known']} 条完整固定轨迹中，只有 {a['fixed']['exits']} 条可离带。"
        "当持续灰区的比例很高时，全部提前转交也会有很高的精确率。应结合召回率、同额简单策略和新增人工工作量判断。",
        "",
    ]
    if behavior["n"]:
        lines += [
            "### 事后核对动作与分类错误",
            "",
            f"首轮前有 {behavior['initial_conflict']} 张出现视觉堆叠和 VLM 分类冲突。"
            f"LLM 有 {behavior['early_reason_conflict']} 次提前转交把冲突列为理由。"
            f"其余路径中，{behavior['after_update']} 张在补查后再次收到判定，"
            f"其中 {behavior['after_update_refer']} 张改为提前转交。"
            f"事后用“初始有冲突就转交，否则继续”回放，完整动作序列与 LLM 一致的有 "
            f"{behavior['conflict_rule_same_path']}/{behavior['n']} 张。"
            "该规则由观察结果启发，未作独立验证，无法推断模型内部依据或知识卡的因果贡献。",
            "",
            f"相对“持续留带”这个目标，LLM 有 {llm['fp']} 个假阳性。"
            f"其中 {behavior['early_exit_wrong']} 张在 A 组离带时分类仍然错误，"
            f"{behavior['early_exit_in_K']} 张已在固定名单内。"
            "提前转交的误报不等于医学判断错误，增加请求也未必增加去重后的人数。",
            "",
        ]
    for k, label in (("precision", "精确率"), ("recall", "召回率"), ("saved", "节省轮次比例")):
        interval = ci.get(k, {})
        bounds = interval.get("ci95")
        if bounds:
            lines += [
                f"- {label}的图像级条件 95% 区间为 {percent(bounds[0])} 至 {percent(bounds[1])}，"
                f"有效重采样 {interval['valid']}/{interval['draws']} 次。"
            ]
    lines += [
        "",
        "## 首折固定复核预算",
        "",
        f"在 651 张中分出拟合 360、校正 80、开发 80 和评估 131 张。评估含 {int(s.malignant)} 张恶性，"
        f"初筛漏检 {int(s.initial_fn)} 张，统一追加复核 K={int(s.k)}。捕获表示进入待复核名单，没有假设人一定改对。"
        "开发集的特异度约束不保证在评估集上达到同一水平。真实肤色只用于分层和最终评估。",
        "",
        *table(summary),
        "",
        "![首折复核命中与分组灵敏度](locked_comparison.png)",
        "",
    ]
    for arm in [NUM, KNN, FUS, SEL]:
        diff = int(s.captured_fn - summary.loc[arm].captured_fn)
        lo, hi = intervals[f"{MAIN}-vs-{arm}"]["hits"]["ci95"]
        lines += [
            f"- 固定融合加 FairCal 相对{NAMES[arm]}捕获变化 {diff:+d} 张，配对条件 95% 区间 [{lo:.1f}, {hi:.1f}]。"
        ]
    lines += [
        "",
        "区间固定当前模型和分折，按图像重采样 2,000 次。不能据此声称患者独立、跨机构泛化或临床有效。"
        "选择性和随机路由使用已取得的模型响应作离线模拟。",
        "",
        "## 可控错误注入与模拟反馈",
        "",
        f"独立检查原批 {audit['routine_checks']['checked']} 张。20 个正常对照中误报 {audit['normal_fp']} 个，"
        f"误改 {audit['normal_modified']} 个。注入后正确定位 {audit['tp']}/20，"
        f"恢复 {audit['restored']}/20，处理不可用 {audit['unavailable']} 个，v1 覆写 {audit['v1_overwritten']} 个。"
        "自动评估文件前后校验一致。下表的人工确认由脚本模拟。",
        "",
        "| 错误类型 | 定位 | 恢复 |",
        "|---|---:|---:|",
    ]
    for key, label in zip(
        ("target_identity", "duplicate_ref", "foreign_ref", "ab_missing", "report_mismatch"),
        ("目标身份错误", "参照重复", "参照越界", "A/B 缺失", "报告引用矛盾"),
    ):
        lines += [f"| {label} | {audit['detected'][key]}/4 | {audit['repaired'][key]}/4 |"]
    lines += [
        "",
        "6 份自然样本的双人盲审完成 0 份。无法估计自然缺陷召回率，也未达到原定 100 正常加 100 注入的验证规模。",
        "",
        "## 请求与复现",
        "",
        f"停止图像采集时已尝试 {transport['base']['physical_attempts']} 次，其中首折对应的请求键共消耗 "
        f"{transport['cohort_attempts']['physical_attempts']} 次尝试，其余 {transport['outside_cohort_attempts']} 次不计入首折。"
        f"图像阶段收到 {transport['base']['status']['ok']} 次有效回执，已知用量 {transport['base']['total_tokens']:,} tokens。"
        f"另有 {transport['base']['missing_usage']} 次用量未知。缩小范围后新增图像请求 0 次。",
        "",
        f"校内文字判定使用 {judge['physical_attempts']}/44 次物理请求，已知用量 {judge['total_tokens']:,} tokens，"
        f"未知用量 {judge['missing_usage']} 次。最短起发间隔 {transport['judge_min_seconds'] or 0:.3f} 秒，"
        f"含间隔的判定阶段跨度 {judge['span_seconds'] or 0:.1f} 秒。没有可核验的货币费用。"
        f"累计两阶段共 {transport['physical']} 次物理请求，串行与退避违规 {transport['interval_violations']} 次。",
        "",
        f"自动化回归通过 {tests['passed']} 项，失败 {tests['failures']} 项，错误 {tests['errors']} 项，跳过 {tests['skipped']} 项。"
        "工程测试与真实试点分列。材料仅保留聚合指标。",
        "",
        "[修订案](../../docs/phase11_pilot.md) · [复现说明](../../docs/phase11_reproduction.md) · "
        "[两组决策](decisions.json) · [注入结果](audit.json) · [各组结果](skin_groups.csv) · "
        "[冻结阈值与校正](locks.csv) · [版本与账本统计](release.json)",
        "",
    ]
    return "\n".join(lines)


def publish_pilot(run, *, plot, incomplete=False):
    snapshot = load_snapshots("full", ["cv1"])[0]
    if snapshot["run_id"] != run:
        raise ValueError("Wrong cv1 snapshot")
    decision = report("full", judge=True, pilot=True, incomplete=incomplete)
    behavior = posthoc(collect_pairs("full", ["cv1"], True, incomplete)[0])
    transport = account(decision)
    src = export("full", pilot=True)
    plot(src)
    build_archives("full", ["cv1"])
    audit = controlled(pilot=True)
    verify_audit(audit, run)
    tests = test_counts(WORK / "pytest_stage2.xml")

    def render(mode, dst):
        if report("full", judge=True, pilot=True, incomplete=incomplete, verify_only=True) != decision:
            raise ValueError("Decision drift")
        snaps, summary, df = checked_export("full", "pilot_metrics", ["cv1"])
        examples("full", {"pilot_metrics": (snaps, summary, df)})
        dst.mkdir()
        for filename in (
            "summary.csv",
            "skin_groups.csv",
            "tone_confusion.csv",
            "folds.csv",
            "paired_uncertainty.json",
            "locked_comparison.png",
        ):
            shutil.copyfile(src / filename, dst / filename)
        paired = pd.read_csv(src / "paired.csv")
        paired.drop(columns=["gained_ids", "lost_ids"]).to_csv(dst / "paired.csv", index=False)
        route = read_json(src / "random_route.json")
        route.pop("hits")
        save_json(dst / "random_route.json", route)
        locked_parameters(snaps).to_csv(dst / "locks.csv", index=False)
        save_json(dst / "decisions.json", decision)
        save_json(dst / "audit.json", audit)
        intervals = read_json(src / "paired_uncertainty.json")
        (dst / "report.md").write_text(
            describe(summary, decision, audit, transport, tests, intervals, behavior), encoding="utf8"
        )
        meta = dict(
            mode=mode,
            confirmatory=False,
            incomplete_snapshot=incomplete,
            run=run,
            transport=transport,
            posthoc=behavior,
            tests=tests,
            artifacts={p.name: digest(p.read_bytes()) for p in sorted(dst.iterdir())},
        )
        save_json(dst / "release.json", meta)
        return meta

    return checked_bundle("pilot_cv1", render)
