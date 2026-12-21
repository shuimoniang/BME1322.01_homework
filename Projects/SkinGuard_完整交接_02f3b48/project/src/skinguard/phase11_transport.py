"""Institution-only serial requests. The SQLite ledger lives outside the study output folders."""

import json
import math
import sqlite3
import time
from contextlib import closing
from email.utils import parsedate_to_datetime
from urllib.parse import urlsplit

import httpx
from filelock import FileLock

from . import llm_client as client
from .phase11_data import PROJECT, canonical, digest
from .vlm_audit import _extract_ab_logprobs

LEDGER = PROJECT / ".runtime" / "phase11_requests.sqlite"
LIMIT = 8200
# Frozen when the cohort was narrowed. Aggregate quotas include failures and retries.
P0_LIMIT = 1538
JUDGE_LIMIT = 44
INTERVAL = 7.5
HOST = "genaiapi.shanghaitech.edu.cn"
PROFILE_PATH_SHA = "1888236633352f78977c3eb0082a5ff8ac738ce610b8c36cae975ae9ab031841"


class Paused(RuntimeError):
    pass


def authorized_config():
    cfg = client.settings()
    u = urlsplit(cfg["base"] or "")
    if (
        u.scheme != "https"
        or u.hostname != HOST
        or u.netloc not in (HOST, HOST + ":443")
        or digest(u.path.rstrip("/").encode()) != PROFILE_PATH_SHA
        or u.query
        or u.fragment
        or not cfg["key"]
        or cfg["model"] != "Qwen-3.8"
    ):
        raise Paused("Unapproved endpoint, missing credentials, or model mismatch")
    return cfg


def after(s):
    if not s:
        return 0
    try:
        return float(s)
    except ValueError:
        try:
            return max(0.0, parsedate_to_datetime(s).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError):
            return 0.0


def interpret(response, stage):
    if stage == "p0":
        a, b, censored, abstain = _extract_ab_logprobs(response)
        if not all(math.isfinite(x) and x <= 1e-5 for x in (a, b)) or censored or abstain:
            raise ValueError("Invalid or incomplete A/B evidence")
        return dict(a=a, b=b)
    decision = json.loads(response.get("content") or "")
    if (
        not isinstance(decision, dict)
        or set(decision) != {"action", "reason"}
        or decision["action"] not in ("continue", "refer")
        or decision["reason"]
        not in ("boundary", "weak_refs", "conflict", "stable", "changing", "unresolved")
    ):
        raise ValueError("Invalid action")
    return decision


def parameters(stage, top_k=20):
    if stage == "p0":
        return dict(temperature=0.0, max_tokens=4, logprobs=True, top_logprobs=top_k)
    if stage == "judge":
        return dict(temperature=0.0, max_tokens=128)
    raise ValueError("Unknown stage")


def offline_judge(messages):
    """Read-only replay for the local UI, with no transport/client initialization."""
    key = Ledger.request_key("judge", messages, parameters("judge"))
    if not LEDGER.is_file():
        return key, None, False
    with closing(sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True, timeout=3)) as db:
        row = db.execute(
            "SELECT result FROM attempts WHERE key=? AND stage='judge' AND status='ok'", (key,)
        ).fetchone()
    return key, json.loads(row[0]) if row else None, bool(row)


class Ledger:
    def __init__(self, path=None):
        path = LEDGER if path is None else path
        self._session = None
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = FileLock(str(path) + ".lock", timeout=180)
        with self.lock, closing(self.db()) as db:
            db.executescript("""
              CREATE TABLE IF NOT EXISTS attempts(
                seq INTEGER PRIMARY KEY, stage TEXT, key TEXT, started REAL,
                ended REAL, status TEXT, wait_until REAL, model TEXT, result TEXT,
                input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER);
              CREATE INDEX IF NOT EXISTS req ON attempts(key);
              CREATE TABLE IF NOT EXISTS recoveries(seq INTEGER PRIMARY KEY, confirmed REAL, note TEXT);
              CREATE TABLE IF NOT EXISTS errors(seq INTEGER PRIMARY KEY, class TEXT);
              CREATE TABLE IF NOT EXISTS unresolved(key TEXT PRIMARY KEY, seq INTEGER, reviewed REAL);
              CREATE TABLE IF NOT EXISTS interrupted(seq INTEGER PRIMARY KEY, reviewed REAL);
              CREATE TABLE IF NOT EXISTS reconnect(key TEXT PRIMARY KEY, seq INTEGER, reviewed REAL);
              CREATE TABLE IF NOT EXISTS rate_reviews(key TEXT PRIMARY KEY, seq INTEGER, reviewed REAL);
              CREATE TABLE IF NOT EXISTS rate_reasons(seq INTEGER PRIMARY KEY, reason TEXT);
              CREATE TABLE IF NOT EXISTS pilot_prefixes(key TEXT PRIMARY KEY);
            """)

    def restrict_to_pilot(self, keys):
        """Install a persistent allow-list shared by every process using this ledger."""
        if not keys or len(keys) > JUDGE_LIMIT or len(keys) != len(set(keys)):
            raise Paused("Invalid pilot prefix list")
        with self.lock, closing(self.db()) as db, db:
            existing = {r[0] for r in db.execute("SELECT key FROM pilot_prefixes")}
            used = {r[0] for r in db.execute("SELECT key FROM attempts WHERE stage='judge'")}
            if (existing and existing != set(keys)) or not used <= set(keys):
                raise Paused("Pilot prefix drift")
            db.executemany("INSERT OR IGNORE INTO pilot_prefixes VALUES(?)", [(k,) for k in keys])

    def close(self):
        if self._session is not None:
            self._session.close()
            self._session = None

    def session(self):
        # The inter-request delay exceeds httpx's default idle lifetime. Reuse one TLS session.
        if self._session is None:
            self._session = httpx.Client(
                trust_env=False,
                follow_redirects=False,
                limits=httpx.Limits(max_connections=1, max_keepalive_connections=1, keepalive_expiry=45),
            )
        return self._session

    def db(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def request_key(stage, messages, params):
        body = [HOST, "Qwen-3.8", stage, "sg11-v1", params, messages]
        return digest(canonical(body).encode())

    def stats(self):
        with closing(self.db()) as db:
            return [
                dict(r)
                for r in db.execute("""SELECT stage,status,count(*) AS n,
                sum(total_tokens) AS tokens,sum(total_tokens IS NULL) AS usage_unknown,
                round(sum(ended-started),3) AS seconds FROM attempts GROUP BY stage,status""")
            ]

    def review_rate(self, seq):
        """Manual restart after a pair of 429s. Keep the provider delay and a 10-minute floor."""
        with self.lock, closing(self.db()) as db, db:
            rows = list(
                db.execute(
                    """SELECT a.*,e.class FROM attempts a LEFT JOIN errors e USING(seq)
                WHERE key=(SELECT key FROM attempts WHERE seq=?) ORDER BY a.seq""",
                    (seq,),
                )
            )
            if len(rows) != 2 or rows[-1]["seq"] != seq or any(r["class"] != "http_429" for r in rows):
                raise Paused("Only a repeatedly rate-limited request can use this recovery")
            db.execute(
                "INSERT OR IGNORE INTO rate_reviews VALUES(?,?,?)", (rows[-1]["key"], seq, time.time())
            )
            db.execute("UPDATE attempts SET wait_until=max(wait_until,ended+600) WHERE seq=?", (seq,))

    def review_connect(self, seq):
        """A single manual recovery for two documented connection failures before HTTP."""
        with self.lock, closing(self.db()) as db, db:
            rows = list(
                db.execute(
                    """SELECT a.*,e.class FROM attempts a LEFT JOIN errors e USING(seq)
                 WHERE key=(SELECT key FROM attempts WHERE seq=?) ORDER BY a.seq""",
                    (seq,),
                )
            )
            if (
                len(rows) != 2
                or rows[-1]["seq"] != seq
                or any(
                    r["status"] != "transient" or r["class"] not in ("ConnectError", "ConnectTimeout")
                    for r in rows
                )
            ):
                raise Paused("Recovery limited to two confirmed pre-HTTP connection failures")
            db.execute("INSERT OR IGNORE INTO reconnect VALUES(?,?,?)", (rows[-1]["key"], seq, time.time()))
            db.execute("UPDATE attempts SET wait_until=max(wait_until,ended+120) WHERE seq=?", (seq,))

    def review_pending(self, seq):
        """Reconcile an interrupted client, after the prior owner released the ledger lock."""
        with self.lock, closing(self.db()) as db, db:
            row = db.execute("SELECT * FROM attempts WHERE seq=?", (seq,)).fetchone()
            now = time.time()
            if (
                not row
                or row["status"] != "pending"
                or row["ended"] is not None
                or now - row["started"] < 90
                or db.execute("SELECT max(seq) FROM attempts").fetchone()[0] != seq
            ):
                raise Paused("Not an interrupted attempt")
            db.execute("INSERT INTO interrupted VALUES(?,?)", (seq, now))
            db.execute(
                "UPDATE attempts SET status='transport_unknown',ended=?,wait_until=? WHERE seq=?",
                (now, now + 60, seq),
            )

    def quarantine(self, seq):
        """After inspection, allow the batch to continue *without* the missing evidence."""
        with self.lock, closing(self.db()) as db, db:
            row = db.execute("SELECT * FROM attempts WHERE seq=?", (seq,)).fetchone()
            if not row or row["status"] not in ("invalid", "transient", "transport_unknown"):
                raise Paused("Not an isolated evidence failure")
            states = db.execute(
                "SELECT seq FROM attempts WHERE key=? ORDER BY seq", (row["key"],)
            ).fetchall()
            if states[-1][0] != seq or self.cached(row["key"]) is not None:
                raise Paused("Superseded attempt")
            db.execute("INSERT OR IGNORE INTO unresolved VALUES(?,?,?)", (row["key"], seq, time.time()))

    def review_unknown(self, seq):
        """Allow one counted repeat only after reconciliation of a missing response."""
        with self.lock, closing(self.db()) as db, db:
            row = db.execute("SELECT * FROM attempts WHERE seq=?", (seq,)).fetchone()
            if row is None or row["status"] != "transport_unknown" or time.time() < row["ended"] + 60:
                raise Paused("Not an eligible missing response")
            n = db.execute("SELECT count(*) FROM attempts WHERE key=?", (row["key"],)).fetchone()[0]
            if n != 1:
                raise Paused("This request already used its recovery")
            db.execute(
                "INSERT OR IGNORE INTO recoveries VALUES(?,?,?)",
                (seq, time.time(), "no local response; original attempt charged; allow one repeat"),
            )

    def cached(self, key):
        with closing(self.db()) as db:
            row = db.execute("SELECT result FROM attempts WHERE key=? AND status='ok'", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def call(self, stage, messages, *, live=False, top_k=20):
        if stage not in ("p0", "judge"):
            raise ValueError(stage)
        params = parameters(stage, top_k)
        key = self.request_key(stage, messages, params)
        cached = self.cached(key)
        if cached is not None:
            return key, cached, True
        with closing(self.db()) as db:
            if db.execute("SELECT 1 FROM unresolved WHERE key=?", (key,)).fetchone() or (
                stage == "judge"
                and db.execute("SELECT 1 FROM attempts WHERE key=? AND status='invalid'", (key,)).fetchone()
            ):
                return key, None, True
        if not live:
            return key, None, False
        if self.path.resolve() != LEDGER.resolve():
            raise Paused("Live requests must use the project ledger")
        cfg = authorized_config()
        with self.lock, closing(self.db()) as db:
            cached = self.cached(key)
            if cached is not None:
                return key, cached, True
            if db.execute("SELECT 1 FROM unresolved WHERE key=?", (key,)).fetchone():
                return key, None, True
            for _ in range(2):
                old = list(
                    db.execute(
                        """SELECT CASE WHEN seq IN (SELECT seq FROM recoveries)
                                      THEN 'transient' ELSE status END FROM attempts WHERE key=? ORDER BY seq""",
                        (key,),
                    )
                )
                extra = (
                    db.execute(
                        """SELECT 1 FROM reconnect WHERE key=?
                                    UNION ALL SELECT 1 FROM rate_reviews WHERE key=?""",
                        (key, key),
                    ).fetchone()
                    is not None
                )
                if len(old) >= 2 + int(extra) or any(x[0] not in ("transient",) for x in old):
                    raise Paused(f"Request already failed or outcome unknown: {key[:12]}")
                total, base = db.execute(
                    "SELECT COUNT(*),COALESCE(SUM(stage='p0'),0) FROM attempts"
                ).fetchone()
                if db.execute("SELECT 1 FROM pilot_prefixes LIMIT 1").fetchone() and (
                    stage != "judge"
                    or not db.execute("SELECT 1 FROM pilot_prefixes WHERE key=?", (key,)).fetchone()
                ):
                    raise Paused("Outside the frozen text-only pilot")
                if (
                    total >= LIMIT
                    or (stage == "p0" and base >= P0_LIMIT)
                    or (stage == "judge" and total - base >= JUDGE_LIMIT)
                ):
                    raise Paused("Request budget exhausted")
                last = db.execute("SELECT * FROM attempts ORDER BY seq DESC LIMIT 1").fetchone()
                if last is not None:
                    if last["ended"] is None:
                        raise Paused("Unreconciled in-flight request")
                    own = db.execute("SELECT max(wait_until) FROM attempts WHERE key=?", (key,)).fetchone()[
                        0
                    ]
                    wait = max(last["started"] + INTERVAL, last["wait_until"], own or 0) - time.time()
                    if wait > 0:
                        time.sleep(wait)
                start = time.time()
                error_detail = rate_reason = None
                with db:
                    seq = db.execute(
                        "INSERT INTO attempts(stage,key,started,status) VALUES(?,?,?,?)",
                        (stage, key, start, "pending"),
                    ).lastrowid
                result, usage, reported, delay = None, {}, None, 0.0
                try:
                    raw = client.chat_completion(
                        messages, config=cfg, session=self.session(), timeout=75.0, **params
                    )
                    usage = raw.get("usage") or {}
                    if not isinstance(usage, dict):
                        usage = {}
                    reported = raw.get("model")
                    if not isinstance(reported, str) or len(reported) > 100:
                        raise ValueError("Missing served model")
                    prior = db.execute("SELECT model FROM attempts WHERE status='ok' LIMIT 1").fetchone()
                    if prior and prior[0] != reported:
                        status = "model_changed"
                    else:
                        result = interpret(raw, stage)
                        status = "ok"
                except httpx.HTTPStatusError as exc:
                    code = exc.response.status_code
                    error_detail = "http_" + str(code)
                    status = f"http_{code}"
                    if code == 429:
                        # Store only a category. Never log gateway bodies or identifiers.
                        body = exc.response.text.lower()
                        rate_reason = next(
                            (
                                name
                                for name, words in (
                                    ("quota", ("quota", "余额", "配额", "额度", "insufficient")),
                                    ("daily", ("per day", "daily", "每日", "每天", "当日")),
                                    ("hourly", ("per hour", "hourly", "每小时")),
                                    ("tokens_per_minute", ("tpm", "tokens per minute")),
                                    ("requests_per_minute", ("rpm", "每分钟", "requests per minute")),
                                    ("concurrency", ("concurrent", "并发")),
                                    ("frequency", ("rate limit", "too many requests", "频繁", "限流")),
                                )
                                if any(w in body for w in words)
                            ),
                            "unspecified",
                        )
                    if code in (429, 500, 502, 503, 504):
                        status = "transient"
                        delay = max(
                            after(exc.response.headers.get("retry-after")), 60.0 if code == 429 else 20.0
                        )
                except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
                    status, delay = "transient", 60.0
                    error_detail = type(exc).__name__
                except (httpx.TimeoutException, httpx.NetworkError, httpx.ProtocolError) as exc:
                    status = "transport_unknown"
                    error_detail = type(exc).__name__
                except (TypeError, ValueError, KeyError, IndexError, ArithmeticError, AttributeError):
                    status = "invalid"
                end = time.time()
                tokens = [
                    usage.get(k) if type(usage.get(k)) is int else None
                    for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                ]
                with db:
                    if rate_reason:
                        db.execute("INSERT INTO rate_reasons VALUES(?,?)", (seq, rate_reason))
                    if error_detail:
                        db.execute("INSERT INTO errors VALUES(?,?)", (seq, error_detail))
                    db.execute(
                        """UPDATE attempts SET ended=?, status=?, wait_until=?, model=?, result=?,
                                  input_tokens=?, output_tokens=?, total_tokens=? WHERE seq=?""",
                        (
                            end,
                            status,
                            max(start + INTERVAL, end + delay),
                            reported if isinstance(reported, str) else None,
                            canonical(result) if status == "ok" else None,
                            *tokens,
                            seq,
                        ),
                    )
                if status == "ok":
                    return key, result, False
                self.close()
                if status == "invalid" and stage == "judge":
                    return key, None, False
                if status != "transient" or old:
                    raise Paused(f"Request {seq} {status} ({key[:12]})")
        raise Paused("Retry limit")
