import json

import pytest
from fastapi.testclient import TestClient

from skinguard.api import create_app
from skinguard.phase11_brief import brief, parse_plan, request

from test_phase11_workflow import Source


@pytest.fixture
def station(tmp_path, monkeypatch):
    monkeypatch.setattr(Source, "image_info", lambda self, image_id: {"class": image_id % 2}, raising=False)
    authority = Source(tmp_path / "batch")
    for row in authority.rows.values():
        row["prob"].update(Round1=0.5, Round2=0.5)
        row["positive"].update(Round1=False, Round2=False)
    app = create_app(tmp_path / "store", agent_only=True, authority=authority)
    client = TestClient(
        app,
        client=("127.0.0.1", 50000),
    )
    return client, authority, "/api/phase10/agent/station", app


def advance(client, base, state, cursor=None):
    cursor = state["cursor"] if cursor is None else cursor
    return client.post(f"{base}/{state['session']}/next", json={"cursor": cursor})


def test_station_steps_cursor_idempotency_and_image_release(station):
    client, _, base, _ = station
    started = client.post(base, json={"case_id": 97}).json()["data"]
    assert started["cursor"] == 1 and started["next"] == "retrieve"
    uid = started["session"]
    assert client.get(f"{base}/{uid}").json()["data"]["cursor"] == 1
    assert client.get(f"{base}/{uid}/image/ref-5").status_code == 404
    assert advance(client, base, started, cursor=2).status_code == 409
    retrieved = advance(client, base, started).json()["data"]
    assert retrieved["cursor"] == 2 and retrieved["next"] == "compare"
    assert advance(client, base, retrieved, cursor=1).json()["data"]["cursor"] == 2
    compared = advance(client, base, retrieved).json()["data"]
    assert compared["next"] == "fusion"
    fused = advance(client, base, compared).json()["data"]
    assert fused["next"] == "expand" and fused["events"][-1]["output"]["gray"]
    assert client.get(f"{base}/{uid}/image/ref-5").status_code == 404
    round2 = advance(client, base, fused).json()["data"]
    assert round2["next"] == "expand" and round2["events"][-1]["output"]["total"] == 8
    assert client.get(f"{base}/{uid}/image/ref-8").status_code == 200
    round3 = advance(client, base, round2).json()["data"]
    assert round3["next"] == "report" and round3["events"][-1]["output"]["total"] == 12
    report = advance(client, base, round3).json()["data"]
    assert report["next"] == "" and report["events"][-1]["output"]["rounds"] == 3
    assert advance(client, base, report).json()["data"]["cursor"] == report["cursor"]
    assert "MUST NEVER APPEAR" not in json.dumps(report)
    assert "forbidden_truth" not in json.dumps(report)


def test_simulated_duplicate_is_blocked_then_verified_repair(station):
    client, _, base, _ = station
    data = client.post(base, json={"case_id": 97, "scenario": "simulated_duplicate"}).json()["data"]
    data = advance(client, base, data).json()["data"]
    assert data["next"] == "" and data["events"][-1]["status"] == "blocked"
    assert data["events"][-1]["output"]["defect"] == "duplicate_ref"
    assert client.get(f"{base}/{data['session']}/image/target").status_code == 404
    key = data["case"]["state"]["key"]
    payload = dict(
        key=key,
        parent=1,
        receipt="repair-1",
        kind="confirm_defect",
        defect="duplicate_ref",
        source="simulated",
    )
    repaired = client.post("/api/phase10/agent/feedback", json=payload)
    assert repaired.status_code == 200
    state = repaired.json()["data"]["history"]["state"]
    assert state["version"] == 2 and state["inspection"]["block"] is False
    current = client.get(f"{base}/{data['session']}").json()["data"]
    assert current["case"]["state"]["version"] == 2
    assert current["cursor"] == 2
    assert current["restoredBrief"]["version"] == 2 and current["restoredBrief"]["source"]=="local"
    assert client.get(f"{base}/{data['session']}/image/ref-12").status_code == 200
    assert (
        client.post("/api/phase10/agent/feedback", json=dict(payload, receipt="repair-2")).status_code
        == 409
    )
    assert "MUST NEVER APPEAR" not in repaired.text


def test_doctor_assessment_is_optional_and_does_not_change_v1(station):
    client, _, base, app = station
    state = client.post("/api/phase10/agent/run", json={"case_id": 97}).json()["data"]["state"]
    key = state["key"]
    before = app.state.case_store.read(key)["automatic_v1"]["artifact"]["prediction"]
    invalid = dict(key=key, parent=1, receipt="assess0", kind="assessment", source="team_review")
    assert client.post("/api/phase10/agent/feedback", json=invalid).status_code == 422
    payload = dict(invalid, verdict="uncertain", issue="compare", note="Models disagree.")
    response = client.post("/api/phase10/agent/feedback", json=payload)
    assert response.status_code == 200
    saved = response.json()["data"]["history"]
    assessment = saved["human_feedback_history"][-1]["request"]
    assert assessment["verdict"] == "uncertain"
    assert assessment["issue"] == "compare"
    after = app.state.case_store.read(key)
    assert after["automatic_v1"]["artifact"]["prediction"] == before
    records = client.get("/api/phase10/agent/records").json()["data"]
    assert records[0]["verdict"] == "uncertain" and records[0]["note"] == "Models disagree."
    assert client.post("/api/phase10/agent/feedback", json=payload).status_code == 200
    assert len(client.get("/api/phase10/agent/records").json()["data"]) == 1


def test_brief_rejects_invalid_or_incomplete_llm_citations_and_falls_back(station, tmp_path):
    client, _, _, _ = station
    state = client.post("/api/phase10/agent/run", json={"case_id": 97}).json()["data"]["state"]
    key, _, data = request(state)
    valid = {"focus": "evidence", "order": [f["id"] for f in data["facts"]]}
    assert parse_plan(json.dumps(valid), data) == valid
    for bad in (
        dict(valid, order=valid["order"][:-1]),
        dict(valid, order=valid["order"] + ["E999"]),
        dict(valid, focus="diagnosis"),
        dict(valid, diagnosis="melanoma"),
    ):
        with pytest.raises(ValueError):
            parse_plan(json.dumps(bad), data)
    fallback = brief(state, tmp_path / "missing-handoffs.sqlite")
    assert fallback["source"] == "local" and fallback["external_calls"] == 0
    assert {f["id"] for f in fallback["facts"]} == {f["id"] for f in data["facts"]}
    assert key == fallback["proof"]
    corrupt=tmp_path / "invalid.sqlite"
    corrupt.write_bytes(b"broken archive")
    assert brief(state,corrupt)==fallback
    assert "MUST NEVER APPEAR" not in json.dumps(fallback)
