"""Interactive, single-batch evidence checks. The client never supplies a score or next tool."""

import sqlite3
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from secrets import token_hex
from threading import RLock
import time
from typing import Literal

from fastapi import Response
from pydantic import BaseModel, ConfigDict, Field

from .phase11_audit import audit, materialize, replay_prediction, warnings
from .phase11_brief import brief
from .phase11_decision import expand, initial, in_band
from .phase11_fit import NUM, RAW, RAG
from .phase11_workflow import VersionConflict
from .store import Problem

BASE = "/api/phase10/agent/station"


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: int = Field(gt=0)
    scenario: Literal["observed", "simulated_duplicate"] = "observed"


class Advance(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    cursor: int = Field(ge=1, le=10)


@dataclass
class Session:
    did: int
    variant: str
    run: str
    uid: str = field(default_factory=lambda: token_hex(16))
    events: list = field(default_factory=list)
    history: list = field(default_factory=list)
    tool: str = "open"
    released: int = 0
    case_key: str | None = None
    bound_version: int | None = None
    lock: RLock = field(default_factory=RLock)

    def step(self, a, store, public):
        if not self.tool:
            return
        tool = self.tool
        started = time.time()
        clock = time.perf_counter()
        try:
            result, next_tool = self.invoke(a, store, public)
            state = "blocked" if result.get("blocked") else "done"
        except (ValueError, KeyError, OSError, TypeError, IndexError, sqlite3.Error) as error:
            result = {"error": type(error).__name__, "blocked": True}
            state = "failed"
            next_tool = ""
            self.released = 0
        self.events.append(
            dict(
                seq=len(self.events) + 1,
                tool=tool,
                started=started,
                elapsed_ms=round((time.perf_counter() - clock) * 1000, 3),
                status=state,
                output=result,
            )
        )
        self.tool = next_tool

    def invoke(self, a, store, public):
        did = self.did
        r = a.row(did)
        if a.run != self.run:
            raise VersionConflict("Batch changed")
        if self.tool == "open":
            a.target(did, verify=True)
            a.revalidate_visual(did)
            return dict(
                target=did,
                first=r["score"][RAW],
                threshold=a.lock["op"][RAW]["threshold"],
                initial_negative=r["initial_negative"],
                visual="frozen_features_verified",
            ), "retrieve"
        if self.tool == "retrieve":
            refs = a.references(did, recalculate=True)
            if self.variant == "simulated_duplicate":
                item = deepcopy(materialize(a, did))
                item["refs"][2] = dict(item["refs"][0])
                self.case_key = store.start(a, did, variant=self.variant, policy="fixed", candidate=item)
                h = public(self.case_key)
                self.bound_version = h["state"]["version"]
                if h["state"]["inspection"]["block"]:
                    self.released = 0
                    return dict(blocked=True, defect="duplicate_ref", slots=[1, 3], simulated=True), ""
                return self.restored(a, h)
            self.released = 4
            return dict(
                panel=refs,
                library_size=len(a.library),
                warnings=["ood_warning"] if r["ood_warning"] else [],
            ), "compare"
        if self.tool == "compare":
            a.verify_files(did)
            ab = a.directions(did, verify=(0, 1)) if a.mode == "full" else []
            signals = [(d["a"] - d["b"]) * (1 - 2 * i) for i, d in enumerate(ab)]
            return dict(
                source="historic_campus" if ab else "local_only",
                signed=signals,
                numeric=r["score"][NUM],
                numeric_threshold=a.lock["op"][NUM]["threshold"],
                vlm=r["score"].get(RAG),
                vlm_threshold=a.lock["op"].get(RAG, {}).get("threshold"),
                warnings=warnings(r),
                ab=ab,
            ), "fusion"
        if self.tool == "fusion":
            item = materialize(a, did)
            if audit(a, did, item)["block"]:
                raise ValueError("No verified evidence")
            p = replay_prediction(a, did, item)
            self.history = [initial(r)]
            gray = did in a.band["ids"]
            return dict(
                round=1,
                p=p["probability"],
                positive=p["positive"],
                gray=gray,
                prediction=p,
                center=a.band["center"],
                width=a.band["width"],
                warnings=warnings(r),
            ), ("expand" if gray else "report")
        if self.tool == "expand":
            current = self.history[-1]
            count = len(current["refs"]) + 4
            a.verify_knowledge()
            a.verify_files(did, count)
            update = expand(current, did, a.source(did), a.lock, a.folder / "knowledge")
            t = update["round"]
            if abs(update["p"] - r["prob"]["Round" + str(t)]) > 1e-10:
                raise ValueError("Round drift")
            panel = [
                dict(id=i, role=a.image_info(i)["class"], similarity=s)
                for i, s in zip(update["refs"][-4:], update["similarities"][-4:])
            ]
            if [ref["role"] for ref in panel] != [1, 0, 1, 0]:
                raise ValueError("Unexpected reference roles")
            self.history.append(update)
            self.released = count
            gray = in_band(update["p"], a.band)
            return dict(
                round=t + 1,
                p=update["p"],
                positive=update["positive"],
                gray=gray,
                panel=panel,
                total=count,
                cards=update["cards"],
                delta=update["p"] - current["p"],
                knowledge="local_bm25",
                may_modify_numeric_risk=False,
            ), ("expand" if gray and t < 2 else "report")
        if self.tool != "report":
            raise ValueError("Unregistered tool")
        self.case_key = store.start(a, did, policy="fixed")
        s = public(self.case_key)["state"]
        self.bound_version = s["version"]
        if s["inspection"]["block"] or s["decision"]["status"] == "unresolved":
            raise ValueError("No verified output")
        if (did in a.band["ids"] and s["decision"]["history"] != self.history) or (
            len(self.history) - 1 != s["decision"]["rounds"]
        ):
            raise ValueError("Interactive and sealed evidence paths differ")
        return dict(
            status=s["decision"]["status"],
            brief=brief(s),
            warnings=s["inspection"]["warnings"],
            human=s["budget"]["request_human"],
            rounds=len(self.history),
        ), ""

    def restored(self, a, h):
        state = h["state"]
        if state["version"] != 2 or state["inspection"]["block"]:
            raise ValueError("Expected a verified repair")
        self.bound_version = state["version"]
        self.released = 4 * (1 + state["decision"]["rounds"])
        a.verify_files(self.did, self.released)
        return dict(
            repaired=True,
            steps=state["change"]["steps"],
            brief=brief(state),
            status=state["decision"]["status"],
            human=state["budget"]["request_human"],
        ), ""

    def view(self, a, public):
        if self.run != a.run:
            raise VersionConflict("Batch changed")
        detail = public(self.case_key) if self.case_key else None
        if detail and detail["state"]["version"] != self.bound_version:
            if detail["state"]["inspection"]["block"]:
                raise ValueError("Blocked new state")
            self.bound_version = detail["state"]["version"]
            self.released = 4 * (1 + detail["state"]["decision"]["rounds"])
        events = self.events
        if (detail and detail["state"]["inspection"]["block"]) or (
            events and events[-1]["status"] == "failed"
        ):
            events = events[-1:]
            unavailable = detail and "source_unavailable" in detail["state"]["inspection"]["defects"]
            if events and (unavailable or events[0]["status"] == "done"):
                events = [dict(events[0], status="failed",
                               output={"blocked": True, "error": "source_unavailable"})]
        else:
            a.verify_files(self.did, max(4, self.released))
            a.verify_knowledge()
        restored = detail and detail["state"]["version"] > 1 and not detail["state"]["inspection"]["block"]
        return dict(
            session=self.uid,
            case_id=self.did,
            variant=self.variant,
            batch=a.fold,
            run=self.run,
            events=events,
            cursor=len(self.events),
            next=self.tool,
            case=detail,
            restoredBrief=brief(detail["state"]) if restored else None,
            restoredGray=[in_band(h["p"], a.band) for h in
                          detail["state"]["decision"].get("history", [])] if restored else [],
        )


def install_station(app, archive, store, public, ok, protect):
    sessions = OrderedDict()
    lock = RLock()

    def find(uid):
        with lock:
            session = sessions.get(uid)
            if session is None:
                raise Problem("SESSION_EXPIRED", "本次阅片已结束，请从队列重新打开。", 404)
            sessions.move_to_end(uid)
            return session

    @app.post(BASE)
    def start(body: Start):
        def work():
            a = archive()
            a.row(body.case_id)
            s = Session(body.case_id, body.scenario, a.run)
            with s.lock:
                s.step(a, store, public)
                data = s.view(a, public)
            with lock:
                sessions[s.uid] = s
                if len(sessions) > 128:
                    sessions.popitem(last=False)
            return data

        return ok(protect(work))

    @app.post(BASE + "/{uid}/next")
    def advance(uid: str, body: Advance):
        def work():
            s = find(uid)
            a = archive()
            with s.lock:
                if body.cursor > len(s.events):
                    raise VersionConflict("Unknown step")
                if body.cursor == len(s.events):
                    s.step(a, store, public)
                return s.view(a, public)

        return ok(protect(work))

    @app.get(BASE + "/{uid}")
    def current(uid: str):
        def work():
            s = find(uid)
            with s.lock:
                return s.view(archive(), public)

        return ok(protect(work))

    @app.get(BASE + "/{uid}/image/{slot}")
    def image(uid: str, slot: str):
        def work():
            s = find(uid)
            a = archive()
            with s.lock:
                if (
                    a.run != s.run
                    or s.events[-1]["status"] == "failed"
                    or (s.case_key and public(s.case_key)["state"]["inspection"]["block"])
                ):
                    raise KeyError("Unavailable image")
                a.verify_files(s.did, max(4, s.released))
                if slot in ("target", "crop"):
                    return a.view(s.did, original=slot == "target")
                if not slot.startswith("ref-") or not slot[4:].isdigit():
                    raise KeyError("Unknown slot")
                idx = int(slot[4:]) - 1
                if idx < 0 or idx >= s.released:
                    raise KeyError("Unreleased image")
                ref = a.source(s.did)["refs"][idx]
                if ref not in a.library:
                    raise ValueError("Foreign reference")
                return a.view(ref)

        return Response(protect(work), media_type="image/jpeg")
