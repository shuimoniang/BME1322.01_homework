"""Doctor handoff with closed evidence references. Never evaluates or changes a prediction."""

import json
import sqlite3
import time
from contextlib import closing

import httpx
from filelock import FileLock

from . import llm_client
from .phase11_archive import seal
from .phase11_data import WORK, canonical
from .phase11_transport import LEDGER, INTERVAL, Paused, after, authorized_config

PATH = WORK.parent / "phase11_handoffs.sqlite"
LIMIT = 8
DEMO = (533, 128)
PILOT = "e6131227a59debfc59c8ab318e46931d241011aa5b7c60afd62481f33bb99519"
PRIOR_DEMO = "8dfc7703caeb5a849f71816079af555a59047bd5f7ab2dd785ac0f91f9126f2d"
PROMPT = """为课程研究原型的复核人员整理现有证据。禁止诊断、推测事实、改写数值、给出医疗建议。
选择最适合的摘要重点，再按重要性排序所有证据编号，每项恰好一次。
只返回 JSON，格式为 {"focus":"从给定候选中选一个代码","order":["E1","E2"]}，证据数量以实际输入为准。
如果已触发转交，优先说明转交原因。模型分歧或参照弱时保留风险提示。\nfocus 必须是 choices 字典中的英文键，例如 evidence。order 只用 facts 内的 id。只输出 JSON 对象，禁止 Markdown 标记。"""


def evidence(state):
    if state["inspection"]["block"] or state["decision"]["status"] == "unresolved":
        raise ValueError("Unverified case")
    p = state["artifact"]["prediction"]
    choice = state["decision"]
    flags = state["inspection"]["warnings"]
    history = choice.get("history") or []
    facts = []

    def add(source, text):
        facts.append(dict(id=f"E{len(facts) + 1}", source=source, text=text))

    if p["initial_negative"]:
        position = "已进入" if p["selected"] else "未进入"
        add("排序", f"初筛阴性，复核排名第 {p['rank']}，{position}前 {p['k']} 名。")
    else:
        add("初筛", "初筛结果为阳性，不占用阴性队列的追加名额。")
    positive=history[-1]["positive"] if history else p["positive"]
    add("自动分类", "末轮模型判为"+("阳性" if positive else "阴性")+"，仅供人工核对。")
    if "conflict" in flags:
        add("双向比较", "视觉与图文模型判断相反，分歧保留。")
    if "ood_warning" in flags:
        add("病例检索", "相似度偏低，参照的解释力有限。")
    if "unstable" in flags:
        add("双向比较", "交换选项次序后信号变化较大，双向结果须一起查看。")
    if history:
        trajectory = " → ".join(f"{s['p']:.1%}" for s in history)
        add("轮次记录", f"恶性分 {trajectory}，共 {len(history[-1]['refs'])} 张参照。")
    status = choice["status"]
    if status == "cap":
        add("停止条件", "三轮判断后仍在灰区，已停止补查，请人工复核。")
    elif status == "early":
        add("停止条件", "实验控制器建议提前交给人工，未自动增加复核名额。")
    elif status == "exit":
        add("停止条件", "恶性分已离开灰区，仍需注意判断可能有误。")
    else:
        add("停止条件", "不在该批的灰区内，不触发追加检索。")
    if history and history[-1].get("cards"):
        add("知识检索", "医学资料用于核对拍摄条件，不参与风险计分。")
    choices = {"evidence": "复核依据"}
    if status in ("early", "cap"):
        choices["handoff"] = "转人工的原因"
    if flags:
        choices["caution"] = "需要留意的分歧与局限"
    if history:
        choices["change"] = "各轮变化与停止条件"
    return dict(facts=facts, choices=choices)


def request(state):
    data = evidence(state)
    msg = [{"role": "system", "content": PROMPT}, {"role": "user", "content": canonical(data)}]
    return seal(["handoff-v1", state["run_id"], state["version"], msg]), msg, data


def valid(plan, data):
    return (
        isinstance(plan, dict)
        and set(plan) == {"focus", "order"}
        and isinstance(plan["focus"], str)
        and plan["focus"] in data["choices"]
        and isinstance(plan["order"], list)
        and all(isinstance(k, str) for k in plan["order"])
        and sorted(plan["order"]) == sorted(f["id"] for f in data["facts"])
    )


def parse_plan(content, data):
    clean = content.strip()
    if clean.startswith("```json") and clean.endswith("```"):
        clean = clean[7:-3].strip()
    parsed = json.loads(clean)
    if not valid(parsed, data):
        raise ValueError("Invalid citations")
    return parsed


def brief(state, path=None):
    path = path or PATH
    key, messages, data = request(state)
    # A historical ordering is reusable only if the exact prompt, quoted facts and focus
    # choices match. The model never received the batch width, a label, or an image here.
    keys = [(key, state["run_id"])]
    if (state["run_id"] == PILOT and state["case_id"] in DEMO and state["variant"] == "observed"
            and state["version"] == 1 and state["policy"] == "fixed"):
        keys.append((seal(["handoff-v1", PRIOR_DEMO, state["version"], messages]), PRIOR_DEMO))
    plan = None
    receipt_run = None
    if path.is_file():
        try:
            with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=.2)) as db:
                for candidate, run in keys:
                    row = db.execute(
                        "SELECT plan,key FROM summaries WHERE key IN (?,?) AND status='ok' "
                        "ORDER BY started LIMIT 1", (candidate, candidate + ":retry1"),
                    ).fetchone()
                    if row:
                        plan = json.loads(row[0])
                        if valid(plan, data):
                            key, receipt_run = row[1], run
                            break
        except (OSError,sqlite3.Error,TypeError,ValueError):
            plan=None
    by_id = {f["id"]: f for f in data["facts"]}
    backed = valid(plan, data)
    if not backed:
        plan = dict(focus="handoff" if "handoff" in data["choices"] else "evidence", order=list(by_id))
    return dict(
        source="campus_llm_cached" if backed else "local",
        version=state["version"],
        heading=data["choices"][plan["focus"]],
        facts=[by_id[k] for k in plan["order"]],
        scope="research_only",
        external_calls=0,
        proof=key,
        receipt_run=receipt_run,
        reused=backed and receipt_run != state["run_id"],
    )


def collect(state, *, retry_transport=False):
    if (
        state["run_id"] != PILOT
        or state["case_id"] not in DEMO
        or state["variant"] != "observed"
        or state["version"] != 1
        or state["policy"] != "fixed"
    ):
        raise Paused("Outside permitted handoffs")
    if brief(state)["source"] == "campus_llm_cached":
        return "ok"
    key, messages, data = request(state)
    with FileLock(str(WORK / "collection.lock"), timeout=0), FileLock(str(LEDGER) + ".lock", timeout=90):
        with closing(sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as study:
            n, end, wait = study.execute(
                "SELECT count(*),max(ended),max(wait_until) FROM attempts"
            ).fetchone()
            if n != 1574 or study.execute("SELECT 1 FROM attempts WHERE status='pending'").fetchone():
                raise Paused("Study ledger changed")
        with closing(sqlite3.connect(PATH)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS summaries(
                key TEXT PRIMARY KEY, started REAL, ended REAL, until_time REAL, status TEXT, plan TEXT, tokens INTEGER)""")
            prior = db.execute("SELECT status FROM summaries WHERE key=?", (key,)).fetchone()
            # A single explicit transport retry has its own physical receipt. Preserve the failed row.
            if prior and prior[0] == "transport_unknown" and retry_transport:
                key += ":retry1"
                prior = db.execute("SELECT status FROM summaries WHERE key=?", (key,)).fetchone()
            if prior:
                return prior[0]
            count, due = db.execute("SELECT count(*),max(until_time) FROM summaries").fetchone()
            if count >= LIMIT or db.execute("SELECT 1 FROM summaries WHERE status='pending'").fetchone():
                raise Paused("Handoff budget reached or an attempt is unresolved")
            cfg = authorized_config()
            delay = max(due or 0, wait, end) - time.time()
            if delay > 0:
                time.sleep(delay)
            started = time.time()
            with db:
                db.execute(
                    "INSERT INTO summaries(key,started,status) VALUES(?,?,'pending')", (key, started)
                )
            plan = tokens = None
            cooldown = 0
            try:
                output = llm_client.chat_completion(
                    messages, config=cfg, max_tokens=180, temperature=0, timeout=45
                )
                tokens = output["usage"].get("total_tokens")
                parsed = parse_plan(output["content"], data)
                status, plan = "ok", canonical(parsed)
            except httpx.HTTPStatusError as exc:
                status = "http_" + str(exc.response.status_code)
                cooldown = max(60, after(exc.response.headers.get("retry-after")))
            except httpx.HTTPError:
                status, cooldown = "transport_unknown", 60
            except (TypeError, AttributeError, KeyError, ValueError, IndexError):
                status = "invalid"
            now = time.time()
            with db:
                db.execute(
                    "UPDATE summaries SET ended=?,until_time=?,status=?,plan=?,tokens=? WHERE key=?",
                    (now, max(started + INTERVAL, now + cooldown), status, plan, tokens, key),
                )
            return status
