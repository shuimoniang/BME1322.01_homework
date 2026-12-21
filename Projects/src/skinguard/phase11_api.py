"""Blind, single-batch loopback API. Only recorded responses may be replayed here."""

import os
from copy import deepcopy
from functools import lru_cache
from typing import Literal

from fastapi import Response
from pydantic import BaseModel, ConfigDict, Field

from .phase11_archive import Archive
from .phase11_audit import materialize, source_unavailable, warnings
from .phase11_workflow import CaseStore, VersionConflict
from .store import Problem


class OpenCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: int = Field(gt=0)
    policy: Literal["fixed", "controller", "audit"] = "fixed"
    scenario: Literal["observed", "simulated_duplicate", "simulated_citation"] = "observed"


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    key: str = Field(pattern="^[0-9a-f]{64}$")
    receipt: str = Field(min_length=1, max_length=100, pattern="^[a-zA-Z0-9_-]+$")
    parent: int = Field(ge=1)
    kind: Literal["confirm_defect", "accept", "escalate", "uncertain", "assessment"]
    verdict: Literal["benign", "malignant", "uncertain"] | None = None
    issue: Literal["input", "retrieve", "compare", "score", "expand", "handoff"] | None = None
    defect: str | None = Field(default=None, max_length=40)
    source: Literal["simulated", "team_review"]
    note: str = Field(default="", max_length=500)


def install(app, root, ok, authority=None):
    store = CaseStore(root / "phase11_feedback.sqlite")
    app.state.case_store = store

    @lru_cache(maxsize=1)
    def archive():
        try:
            if authority is not None:
                return authority
            base = Archive(
                os.environ.get("SKINGUARD_AGENT_MODE", "full"),
                os.environ.get("SKINGUARD_AGENT_BATCH", "cv1"),
            )
            from .phase11_demo import demonstration
            return demonstration(base)
        except (OSError, ValueError, KeyError, TypeError):
            raise Problem("BATCH_UNAVAILABLE", "本地证据批次未完成或未通过完整性校验", 409) from None

    def protect(callback):
        try:
            return callback()
        except VersionConflict:
            raise Problem("VERSION_CONFLICT", "版本已更新或相同回执内容冲突", 409) from None
        except KeyError:
            raise Problem("NOT_FOUND", "找不到当前批次的记录", 404) from None
        except (ValueError, OSError, TypeError, IndexError):
            raise Problem("INVALID_EVIDENCE", "证据缺失、反馈不合法或作用域不符", 422) from None

    def history(key):
        state = store.read(key)
        if state["state"]["run_id"] != archive().run:
            raise KeyError("Unknown batch")
        return state

    def public_history(key):
        data = history(key)
        hidden = set()
        for s in data["versions"]:
            did = s["case_id"]
            count = 4 * (s["decision"].get("rounds", 0) + 1)
            changed = source_unavailable(archive(), did, count)
            if changed or s["inspection"]["block"]:
                hidden.add(s["version"])
                if changed:
                    s["inspection"].update(block=True, repairable=False, root_cause=None)
                    if "source_unavailable" not in s["inspection"]["defects"]:
                        s["inspection"]["defects"].append("source_unavailable")
                s["artifact"] = {"status": "withheld_pending_verification"}
                s["decision"] = {"status": "blocked_evidence", "rounds": 0}
                s["change"] = {}
                s["budget"].update(exceptional=True, request_human=False)
        for rr in data["report_history"]:
            if rr["version"] in hidden:
                rr.update(report=None, blocked=True)
        data["trace"] = [
            r
            if r["version"] not in hidden
            else {**r, "content": {"status": "withheld_pending_verification"}}
            for r in data["trace"]
        ]
        return data

    from .phase11_station import install_station

    install_station(app, archive, store, public_history, ok, protect)

    @app.get("/api/phase10/agent/records")
    def records():
        a = archive()
        with store.connect() as db:
            import json

            rows = db.execute(
                """SELECT f.created, f.parent, f.request, f.receipt,
                         json_extract(v.state, '$.case_id') AS did, json_extract(v.state, '$.variant') AS variant
                         FROM feedback f JOIN versions v ON v.subject=f.subject AND f.parent=v.version
                         WHERE json_extract(v.state,'$.run_id')=? AND json_extract(f.request,'$.kind')='assessment'
                         ORDER BY f.created DESC LIMIT 300""",
                (a.run,),
            ).fetchall()
            return ok(
                [
                    dict(
                        case_id=r["did"],
                        at=r["created"],
                        version=r["parent"],
                        receipt=r["receipt"],
                        variant=r["variant"],
                        **json.loads(r["request"]),
                    )
                    for r in rows
                ]
            )

    @app.get("/api/phase10/agent/queue")
    def queue():
        a = archive()
        rows = []
        for i, r in a.rows.items():
            if source_unavailable(a, i):
                rows.append(dict(case_id=i, status="blocked_evidence", warnings=["source_unavailable"]))
            else:
                rows.append(
                    dict(
                        case_id=i,
                        initial_negative=r["initial_negative"],
                        rank=r["rank"],
                        selected=r["selected"][r["main"]],
                        gray=i in a.band["ids"],
                        probability=r["prob"][r["main"]],
                        warnings=warnings(r),
                    )
                )
        return ok(
            dict(
                run_id=a.run,
                batch=a.fold,
                mode=a.mode,
                arm=a.lock["main"],
                k=a.lock["k"],
                n=a.lock["n_neg"],
                center=a.band["center"],
                width=a.band["width"],
                protocol=a.band.get("policy","pilot_rank"),
                base_count=a.band.get("base_count"),
                base_run=getattr(a,"base_run",a.run),
                rows=rows,
                external_calls_enabled=False,
            )
        )

    @app.post("/api/phase10/agent/run")
    def run(body: OpenCase):
        def work():
            a = archive()
            a.row(body.case_id)
            if hasattr(a,"base_run") and body.policy=="controller":
                raise ValueError("Historical pilot decisions cannot be applied to a different band")
            candidate = None
            if body.scenario != "observed":
                candidate = deepcopy(materialize(a, body.case_id))
                if body.scenario == "simulated_duplicate":
                    candidate["refs"][2] = dict(candidate["refs"][0])
                else:
                    candidate["report"]["reference_ids"][1] = body.case_id
            key = store.start(
                a, body.case_id, policy=body.policy, variant=body.scenario, candidate=candidate
            )
            return public_history(key)

        return ok(protect(work))

    @app.get("/api/phase10/agent/trace/{key}")
    def get_case(key: str):
        return ok(protect(lambda: public_history(key)))

    @app.post("/api/phase10/agent/feedback")
    def feedback(body: Feedback):
        def work():
            if body.kind == "assessment" and public_history(body.key)["state"]["inspection"]["block"]:
                raise ValueError("Evidence is blocked")
            history(body.key)
            outcome = store.feedback(archive(), **body.model_dump())
            return dict(receipt=outcome, history=public_history(body.key))

        return ok(protect(work))

    @app.get("/api/phase10/agent/image/{key}/{slot}")
    def image(key: str, slot: str):
        def work():
            s = public_history(key)["state"]
            a = archive()
            did = s["case_id"]
            if s["inspection"]["block"]:
                raise KeyError("Evidence not released")
            if slot in ("target", "crop"):
                return a.view(did, original=slot == "target")
            if not slot.startswith("ref-") or not slot[4:].isdigit():
                raise KeyError("Invalid slot")
            idx = int(slot[4:]) - 1
            observed = s["decision"].get("history")
            refs = observed[-1]["refs"] if observed else [v["id"] for v in s["artifact"]["refs"]]
            if (
                not 0 <= idx < len(refs)
                or refs[idx] not in a.library
                or refs[idx] not in a.source(did)["refs"][: len(refs)]
            ):
                raise KeyError("Outside the observed panel")
            return a.view(refs[idx])

        return Response(protect(work), media_type="image/jpeg")
