import math
from contextlib import closing

import httpx
import pytest

from skinguard import phase11_transport as transport


class Clock:
    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def evidence():
    return {
        "model": "Qwen-3.8",
        "content": "A",
        "logprobs": {
            "content": [
                {
                    "token": "A",
                    "top_logprobs": [
                        {"token": "A", "logprob": math.log(0.7)},
                        {"token": "B", "logprob": math.log(0.3)},
                    ],
                }
            ]
        },
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
    }


def judge():
    return {"model": "Qwen-3.8", "content": '{"action":"continue","reason":"stable"}'}


@pytest.fixture
def ledger_env(tmp_path, monkeypatch):
    path = tmp_path / "requests.sqlite"
    clock = Clock()
    calls = []
    monkeypatch.setattr(transport, "LEDGER", path)
    monkeypatch.setattr(transport, "PROFILE_PATH_SHA", transport.digest(b"/v1"))
    monkeypatch.setattr(transport, "time", clock)
    monkeypatch.setattr(
        transport.client,
        "settings",
        lambda: {
            "base": "https://genaiapi.shanghaitech.edu.cn/v1",
            "key": "test-only",
            "model": "Qwen-3.8",
        },
    )

    def fake_client(messages, **kwargs):
        calls.append((clock.time(), messages, kwargs))
        return evidence() if kwargs.get("logprobs") else judge()

    monkeypatch.setattr(transport.client, "chat_completion", fake_client)
    return transport.Ledger(path), clock, calls, path


def rows(ledger):
    with closing(ledger.db()) as db:
        return [dict(r) for r in db.execute("SELECT * FROM attempts ORDER BY seq")]


def test_cache_survives_reopen_and_offline_miss(ledger_env):
    ledger, _, calls, path = ledger_env
    messages = [{"role": "user", "content": "one"}]
    key, value, hit = ledger.call("p0", messages, live=True)
    assert not hit and value["a"] == pytest.approx(math.log(0.7))
    reopened = transport.Ledger(path)
    assert reopened.call("p0", messages, live=True) == (key, value, True)
    assert reopened.call("p0", messages, live=False) == (key, value, True)
    assert reopened.call("p0", [{"role": "user", "content": "two"}])[1:] == (None, False)
    assert len(calls) == len(rows(ledger)) == 1


def test_start_interval_persists_across_reopen(ledger_env):
    ledger, clock, calls, path = ledger_env
    ledger.call("p0", [{"content": "one"}], live=True)
    transport.Ledger(path).call("judge", [{"content": "two"}], live=True)
    assert calls[1][0] - calls[0][0] >= transport.INTERVAL
    assert clock.sleeps == pytest.approx([transport.INTERVAL])


def test_physical_budget_reserves_capacity_for_judge(ledger_env, monkeypatch):
    ledger, _, calls, _ = ledger_env
    monkeypatch.setattr(transport, "LIMIT", 3)
    monkeypatch.setattr(transport, "P0_LIMIT", 1)
    ledger.call("p0", ["a"], live=True)
    with pytest.raises(transport.Paused, match="budget"):
        ledger.call("p0", ["b"], live=True)
    ledger.call("judge", ["b"], live=True)
    ledger.call("judge", ["c"], live=True)
    with pytest.raises(transport.Paused, match="budget"):
        ledger.call("judge", ["d"], live=True)
    assert len(calls) == len(rows(ledger)) == 3


def test_429_retries_after_persisted_backoff(ledger_env, monkeypatch):
    ledger, clock, calls, _ = ledger_env

    def rate_limited(messages, **kwargs):
        calls.append(clock.time())
        if len(calls) == 1:
            response = httpx.Response(
                429, headers={"Retry-After": "90"}, request=httpx.Request("POST", "https://example.invalid")
            )
            response.raise_for_status()
        return judge()

    monkeypatch.setattr(transport.client, "chat_completion", rate_limited)
    _, value, hit = ledger.call("judge", ["a"], live=True)
    assert value["action"] == "continue" and not hit
    assert calls[1] - calls[0] >= 90
    assert [r["status"] for r in rows(ledger)] == ["transient", "ok"]


def test_unknown_transport_never_fills_or_retries(ledger_env, monkeypatch):
    ledger, _, _, _ = ledger_env
    calls = []

    def timeout(*args, **kwargs):
        calls.append(1)
        raise httpx.ReadTimeout("unknown outcome")

    monkeypatch.setattr(transport.client, "chat_completion", timeout)
    for _ in range(2):
        with pytest.raises(transport.Paused):
            ledger.call("p0", ["a"], live=True)
    (row,) = rows(ledger)
    assert row["status"] == "transport_unknown" and row["result"] is None
    assert len(calls) == 1


def test_censored_ab_never_fills_or_retries(ledger_env, monkeypatch):
    ledger, _, _, _ = ledger_env
    calls = []

    def censored(*args, **kwargs):
        calls.append(1)
        response = evidence()
        response["logprobs"]["content"][0]["top_logprobs"].pop()
        return response

    monkeypatch.setattr(transport.client, "chat_completion", censored)
    for _ in range(2):
        with pytest.raises(transport.Paused):
            ledger.call("p0", ["a"], live=True)
    (row,) = rows(ledger)
    assert row["status"] == "invalid" and row["result"] is None
    assert len(calls) == 1


@pytest.mark.parametrize(
    "base",
    [
        "https://example.invalid/v1",
        "https://genaiapi.shanghaitech.edu.cn/another-tenant",
        "http://genaiapi.shanghaitech.edu.cn/v1",
        "https://genaiapi.shanghaitech.edu.cn.evil.invalid/v1",
        "https://genaiapi.shanghaitech.edu.cn@evil.invalid/v1",
    ],
)
def test_unapproved_host_rejected_before_client(ledger_env, monkeypatch, base):
    ledger, _, calls, _ = ledger_env
    monkeypatch.setattr(
        transport.client,
        "settings",
        lambda: {
            "base": base,
            "key": "test-only",
            "model": "Qwen-3.8",
        },
    )
    with pytest.raises(transport.Paused, match="Unapproved"):
        ledger.call("p0", ["a"], live=True)
    assert not calls and not rows(ledger)


def test_reviewed_pending_counts_and_stays_cold_for_sixty_seconds(ledger_env):
    ledger, clock, calls, _ = ledger_env
    msg = ["orphan"]
    params = dict(temperature=0.0, max_tokens=128)
    key = ledger.request_key("judge", msg, params)
    with closing(ledger.db()) as db, db:
        db.execute(
            "insert into attempts(stage,key,started,status) values('judge',?,?,'pending')",
            (key, clock.time()),
        )
    with pytest.raises(transport.Paused):
        ledger.review_pending(1)
    clock.sleep(91)
    ledger.review_pending(1)
    with pytest.raises(transport.Paused):
        ledger.review_unknown(1)
    with pytest.raises(transport.Paused):
        ledger.call("judge", msg, live=True)
    clock.sleep(60)
    ledger.review_unknown(1)
    ledger.call("judge", msg, live=True)
    assert [r["status"] for r in rows(ledger)] == ["transport_unknown", "ok"]
    assert len(calls) == 1


def test_quarantined_broken_direction_does_not_block_next(ledger_env, monkeypatch):
    ledger, _, calls, _ = ledger_env

    def send(messages, **kwargs):
        calls.append(messages)
        return evidence() if messages == ["good"] else {"model": "Qwen-3.8"}

    monkeypatch.setattr(transport.client, "chat_completion", send)
    with pytest.raises(transport.Paused):
        ledger.call("p0", ["bad"], live=True)
    ledger.quarantine(1)
    assert ledger.call("p0", ["bad"], live=True)[1:] == (None, True)
    assert ledger.call("p0", ["good"], live=True)[1] is not None
    assert calls == [["bad"], ["good"]]
    with pytest.raises(transport.Paused):
        ledger.quarantine(2)
    assert ledger.call("judge", ["bad"], live=True)[1:] == (None, False)
    assert ledger.call("judge", ["bad"], live=True)[1:] == (None, True)
    assert len(calls) == 3


def test_manual_connection_recovery_is_capped_and_cools_down(ledger_env, monkeypatch):
    ledger, clock, calls, _ = ledger_env

    def fail(*args, **kwargs):
        calls.append(clock.time())
        raise httpx.ConnectTimeout("before HTTP")

    monkeypatch.setattr(transport.client, "chat_completion", fail)
    with pytest.raises(transport.Paused):
        ledger.call("p0", ["picture"], live=True)
    assert len(calls) == 2
    with pytest.raises(transport.Paused):
        ledger.call("p0", ["picture"], live=True)
    ledger.review_connect(2)
    with pytest.raises(transport.Paused):
        ledger.call("p0", ["picture"], live=True)
    assert len(calls) == 3 and calls[2] - calls[1] >= 120
    with pytest.raises(transport.Paused):
        ledger.review_connect(3)
    with pytest.raises(transport.Paused):
        ledger.call("p0", ["picture"], live=True)
    assert len(calls) == 3


def test_two_429_require_review_and_ten_minute_cooldown(ledger_env, monkeypatch):
    ledger, clock, calls, _ = ledger_env

    def limited(*args, **kwargs):
        calls.append(clock.time())
        if len(calls) < 3:
            httpx.Response(
                429,
                json={"message": "requests per minute"},
                request=httpx.Request("POST", "https://example.invalid"),
            ).raise_for_status()
        return judge()

    monkeypatch.setattr(transport.client, "chat_completion", limited)
    with pytest.raises(transport.Paused):
        ledger.call("judge", ["message"], live=True)
    assert len(calls) == 2
    with pytest.raises(transport.Paused):
        ledger.review_connect(2)
    ledger.review_rate(2)
    ledger.call("judge", ["message"], live=True)
    assert len(calls) == 3 and calls[2] - calls[1] >= 600
    with closing(ledger.db()) as db:
        assert db.execute("select distinct reason from rate_reasons").fetchone()[0] == "requests_per_minute"


def test_pilot_allowlist_survives_process_restart(ledger_env):
    import subprocess
    import sys

    ledger, _, calls, path = ledger_env
    key = ledger.request_key("judge", ["allowed"], transport.parameters("judge"))
    ledger.restrict_to_pilot([key])
    with pytest.raises(transport.Paused, match="drift"):
        ledger.restrict_to_pilot(["different"])
    code = """
import sys
from pathlib import Path
from skinguard import phase11_transport as t
t.LEDGER = Path(sys.argv[1])
t.authorized_config = lambda: {}
t.client.chat_completion = lambda *a, **k: {"model":"Qwen-3.8", "content":'{"action":"continue","reason":"stable"}'}
t.Ledger.session = lambda self: None
l = t.Ledger(t.LEDGER)
for stage, msg in [("p0", ["allowed"]), ("judge", ["stranger"])]:
    try:
        l.call(stage, msg, live=True)
    except t.Paused as e:
        assert "pilot" in str(e)
    else:
        raise AssertionError("unexpected send")
assert l.call("judge", ["allowed"], live=True)[1]["action"] == "continue"
"""
    subprocess.run([sys.executable, "-B", "-X", "utf8", "-c", code, str(path)], check=True)
    assert not calls
    assert [(r["stage"], r["status"]) for r in rows(ledger)] == [("judge", "ok")]


def test_pilot_retry_charged_and_cache_free_at_44(ledger_env, monkeypatch):
    ledger, clock, calls, _ = ledger_env
    messages = ["allowed"]
    key = ledger.request_key("judge", messages, transport.parameters("judge"))
    ledger.restrict_to_pilot([key])
    with closing(ledger.db()) as db, db:
        db.executemany(
            "INSERT INTO attempts(stage,key,started,ended,status,wait_until) VALUES('judge',?,0,1,'transient',1)",
            [(f"prior-{i}",) for i in range(42)],
        )

    def flaky(*args, **kwargs):
        calls.append(clock.time())
        if len(calls) == 1:
            httpx.Response(503, request=httpx.Request("POST", "https://example.invalid")).raise_for_status()
        return judge()

    monkeypatch.setattr(transport.client, "chat_completion", flaky)
    _, result, hit = ledger.call("judge", messages, live=True)
    assert result and not hit and len(calls) == 2
    assert len(rows(ledger)) == transport.JUDGE_LIMIT == 44
    assert ledger.call("judge", messages, live=True) == (key, result, True)
    assert len(calls) == 2 and len(rows(ledger)) == 44


def test_pilot_blocks_retry_before_45th_send(ledger_env, monkeypatch):
    ledger, clock, calls, _ = ledger_env
    messages = ["allowed"]
    key = ledger.request_key("judge", messages, transport.parameters("judge"))
    ledger.restrict_to_pilot([key])
    with closing(ledger.db()) as db, db:
        db.executemany(
            "INSERT INTO attempts(stage,key,started,ended,status,wait_until) VALUES('judge',?,0,1,'transient',1)",
            [(f"prior-{i}",) for i in range(43)],
        )

    def fail(*args, **kwargs):
        calls.append(clock.time())
        httpx.Response(503, request=httpx.Request("POST", "https://example.invalid")).raise_for_status()

    monkeypatch.setattr(transport.client, "chat_completion", fail)
    with pytest.raises(transport.Paused, match="budget"):
        ledger.call("judge", messages, live=True)
    assert len(calls) == 1 and len(rows(ledger)) == 44
    assert rows(ledger)[-1]["status"] == "transient"
