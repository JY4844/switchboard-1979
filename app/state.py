"""Deterministic game state, SQLite WAL persistence, rate limits, and Twilio signature/token guards."""

from __future__ import annotations

import base64
import contextlib
import dataclasses
import datetime as dt
import hashlib
import hmac
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Mapping

DEPRECATED_MODEL_PREFIXES = ("gpt-4o-mini", "gemini-2.5-flash")


def is_deprecated_model(model_name: str) -> bool:
    m = (model_name or "").strip().lower()
    return any(m == pref or m.startswith(pref + "-") for pref in DEPRECATED_MODEL_PREFIXES)


@dataclasses.dataclass(frozen=True)
class NpcProfile:
    key: str
    digit: str
    name: str
    role: str
    voice_env: str
    default_voice: str
    persona: str


NPCS: dict[str, NpcProfile] = {
    "1": NpcProfile(
        key="operator",
        digit="1",
        name="Maren",
        role="Night Switchboard Operator",
        voice_env="VOICE_OPERATOR",
        default_voice="UgBBYS2sOqTuMpoF3BR0",
        persona=(
            "You are Maren, the breathless 1979 night switchboard operator at Deep Ocean Station Borealis. "
            "Water is leaking into Deck C. You know the emergency hatch requires a three-digit override code "
            "split between the Engine Chief on line two and the Cryptographer on line three."
        ),
    ),
    "2": NpcProfile(
        key="engineer",
        digit="2",
        name="Chief Kovacs",
        role="Engine Room Chief",
        voice_env="VOICE_ENGINEER",
        default_voice="pNInz6obpgDQGcFmaJgB",
        persona=(
            "You are Chief Kovacs in the roaring engine room of Station Borealis in 1979. "
            "You are gruff, skeptical, and fighting rising pressure. If trust is at least fifty, "
            "you reveal only the first two digits of the override code: four, seven."
        ),
    ),
    "3": NpcProfile(
        key="crypto",
        digit="3",
        name="Dr. Vance",
        role="Cipher Officer",
        voice_env="VOICE_CRYPTO",
        default_voice="EXAVITQu4vr4xnSDxMaL",
        persona=(
            "You are Dr. Vance in the sealed cipher booth of Station Borealis in 1979. "
            "You speak calmly despite low oxygen. If the caller mentions pressure or Chief Kovacs, "
            "you reveal only the final third digit of the override code: two. You do not know the first two digits."
        ),
    ),
}


def resolve_voice_id(npc: NpcProfile) -> str:
    return (os.environ.get(npc.voice_env) or npc.default_voice).strip()


def hash_caller_id(caller_id: str) -> str:
    salt = (os.environ.get("CALLER_HASH_SALT") or "switchboard-1979-default-salt").strip()
    if not salt:
        salt = "switchboard-1979-default-salt"
    return hashlib.sha256(f"{salt}:{caller_id}".encode("utf-8")).hexdigest()[:24]


def _ws_token_secret() -> str:
    for key in ("TWILIO_AUTH_TOKEN", "CALLER_HASH_SALT"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    return "switchboard-dev-secret"


def mint_ws_token(caller_hash: str, ttl_sec: int = 300, now_ts: int | None = None) -> str:
    """Mints a short-lived HMAC-SHA256 token with a unique nonce so /ws rejects replays."""
    secret = _ws_token_secret()
    exp = int(now_ts if now_ts is not None else time.time()) + ttl_sec
    nonce = uuid.uuid4().hex[:10]
    body = f"{caller_hash}.{exp}.{nonce}"
    sig = hmac.new(secret.encode("utf-8"), body.encode("utf-8"), hashlib.sha256).hexdigest()[:32]
    return f"{body}.{sig}"


def verify_ws_token(token: str, now_ts: int | None = None) -> str | None:
    """Verifies a /twiml-minted WS token; returns caller_hash if valid and unexpired, else None."""
    if not token or token.count(".") != 3:
        return None
    caller_hash, exp_str, nonce, sig = token.split(".", 3)
    try:
        exp = int(exp_str)
    except ValueError:
        return None
    now = int(now_ts if now_ts is not None else time.time())
    if now > exp:
        return None
    secret = _ws_token_secret()
    expected = hmac.new(
        secret.encode("utf-8"), f"{caller_hash}.{exp_str}.{nonce}".encode("utf-8"), hashlib.sha256
    ).hexdigest()[:32]
    return caller_hash if hmac.compare_digest(expected, sig) else None


def sanitize_for_speech(text: str, max_words: int = 38) -> str:
    """Strips Markdown/formatting symbols and bounds length for natural spoken TTS."""
    cleaned = re.sub(r"[*_`#>~\[\](){}]", " ", text or "")
    cleaned = re.sub(r"^\s*[-•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = cleaned.split(" ")
    if len(words) > max_words:
        cleaned = " ".join(words[:max_words]).rstrip(",;:") + "."
    return cleaned or "Stay on the line, I am patching you through now."


def validate_twilio_signature(
    auth_token: str,
    external_url: str,
    form_params: Mapping[str, str],
    signature_header: str,
) -> bool:
    """Validates Twilio X-Twilio-Signature (HMAC-SHA1 over URL + sorted POST params)."""
    if not auth_token or not signature_header:
        return False
    payload = external_url + "".join(f"{k}{form_params[k]}" for k in sorted(form_params.keys()))
    mac = hmac.new(auth_token.encode("utf-8"), payload.encode("utf-8"), hashlib.sha1).digest()
    expected = base64.b64encode(mac).decode("ascii")
    return hmac.compare_digest(expected, signature_header.strip())


def is_past_shutdown(now_utc: dt.datetime | None = None) -> bool:
    """Fails closed (returns True) on unparseable AUTO_SHUTDOWN_UTC and normalizes naive timestamps to UTC."""
    raw = (os.environ.get("AUTO_SHUTDOWN_UTC") or "2027-02-17T10:00:00Z").strip()
    try:
        cutoff = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if cutoff.tzinfo is None:
            cutoff = cutoff.replace(tzinfo=dt.timezone.utc)
    except ValueError:
        return True
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    return now >= cutoff


@dataclasses.dataclass
class CallWorldState:
    caller_hash: str
    active_line: str = "1"
    oxygen_pct: float = 84.0
    panic_level: int = 35
    trust_score: int = 45
    unlocked_clues: list[str] = dataclasses.field(default_factory=list)
    call_count: int = 1
    dtmf_buffer: str = ""
    ending: str = ""

    def tick_one_second(self) -> None:
        self.oxygen_pct = max(0.0, round(self.oxygen_pct - 0.35, 2))
        if self.oxygen_pct < 40.0:
            self.panic_level = min(100, self.panic_level + 1)

    def apply_dtmf(self, digit: str) -> tuple[bool, str]:
        """Handles line switching (1/2/3) and 3-digit escape code (4-7-2)."""
        d = (digit or "").strip()
        if not d:
            return False, ""
        self.dtmf_buffer = (self.dtmf_buffer + d)[-6:]
        if self.dtmf_buffer.endswith("472"):
            self.ending = "escaped_override_472"
            if "override_472" not in self.unlocked_clues:
                self.unlocked_clues.append("override_472")
            return False, "Override code four seven two accepted. The bulkhead hatch is opening now!"
        if d in NPCS and d != self.active_line:
            self.active_line = d
            npc = NPCS[d]
            return True, f"Line patched to extension {d}. This is {npc.name}, {npc.role}. Go ahead."
        if d == "*":
            return False, f"Status report: oxygen at {int(self.oxygen_pct)} percent, active line {self.active_line}."
        if d == "#":
            return False, "Dial one for Operator, two for Engine Room, three for Cipher Booth, or enter the three digit override code."
        return False, ""


class StateStore:
    """SQLite WAL persistence for Caller ID cross-call memory and atomic rate-limit enforcement."""

    def __init__(self, db_path: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self, *, immediate: bool = False):
        conn = sqlite3.connect(str(self.db_path), timeout=5.0, isolation_level=None if immediate else "")
        try:
            conn.execute("PRAGMA synchronous=NORMAL;")
            if immediate:
                conn.execute("BEGIN IMMEDIATE;")
                try:
                    yield conn
                    conn.execute("COMMIT;")
                except Exception:
                    with contextlib.suppress(sqlite3.Error):
                        conn.execute("ROLLBACK;")
                    raise
            else:
                with conn:
                    yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS caller_state (
                        caller_hash TEXT PRIMARY KEY,
                        active_line TEXT NOT NULL,
                        oxygen_pct REAL NOT NULL,
                        panic_level INTEGER NOT NULL,
                        trust_score INTEGER NOT NULL,
                        unlocked_clues TEXT NOT NULL,
                        call_count INTEGER NOT NULL,
                        ending TEXT NOT NULL DEFAULT '',
                        updated_at REAL NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS call_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        caller_hash TEXT NOT NULL,
                        started_at REAL NOT NULL
                    )
                    """
                )
                # Backfill `ending` column if migrating an older DB
                cols = {r[1] for r in conn.execute("PRAGMA table_info(caller_state)").fetchall()}
                if "ending" not in cols:
                    conn.execute("ALTER TABLE caller_state ADD COLUMN ending TEXT NOT NULL DEFAULT ''")
        finally:
            conn.close()

    def journal_mode(self) -> str:
        with self._connect() as conn:
            return str(conn.execute("PRAGMA journal_mode;").fetchone()[0]).lower()

    def check_and_record_rate_limit(
        self,
        caller_hash: str,
        *,
        max_per_hour: int = 3,
        max_per_day_global: int = 25,
        now_ts: float | None = None,
    ) -> tuple[bool, str]:
        """Atomically checks hourly/daily caps inside BEGIN IMMEDIATE and prunes stale log rows."""
        now = now_ts if now_ts is not None else time.time()
        with self._connect(immediate=True) as conn:
            conn.execute("DELETE FROM call_log WHERE started_at < ?", (now - 172800.0,))
            hour_cnt = conn.execute(
                "SELECT COUNT(*) FROM call_log WHERE caller_hash = ? AND started_at >= ?",
                (caller_hash, now - 3600.0),
            ).fetchone()[0]
            if hour_cnt >= max_per_hour:
                return False, "caller_hourly_limit"
            day_cnt = conn.execute(
                "SELECT COUNT(*) FROM call_log WHERE started_at >= ?",
                (now - 86400.0,),
            ).fetchone()[0]
            if day_cnt >= max_per_day_global:
                return False, "global_daily_limit"
            conn.execute(
                "INSERT INTO call_log (caller_hash, started_at) VALUES (?, ?)",
                (caller_hash, now),
            )
        return True, "ok"

    def load_or_create(self, caller_hash: str) -> tuple[CallWorldState, bool]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT active_line, oxygen_pct, panic_level, trust_score, unlocked_clues, call_count, ending "
                "FROM caller_state WHERE caller_hash = ?",
                (caller_hash,),
            ).fetchone()
            if row:
                clues = json.loads(row[4]) if row[4] else []
                active = str(row[0]) if str(row[0]) in NPCS else "1"
                st = CallWorldState(
                    caller_hash=caller_hash,
                    active_line=active,
                    oxygen_pct=max(25.0, float(row[1])),
                    panic_level=int(row[2]),
                    trust_score=int(row[3]),
                    unlocked_clues=list(clues),
                    call_count=int(row[5]) + 1,
                    ending=str(row[6] or ""),
                )
                return st, True
        return CallWorldState(caller_hash=caller_hash), False

    def save(self, state: CallWorldState) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO caller_state
                  (caller_hash, active_line, oxygen_pct, panic_level, trust_score, unlocked_clues, call_count, ending, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(caller_hash) DO UPDATE SET
                  active_line=excluded.active_line,
                  oxygen_pct=excluded.oxygen_pct,
                  panic_level=excluded.panic_level,
                  trust_score=excluded.trust_score,
                  unlocked_clues=excluded.unlocked_clues,
                  call_count=excluded.call_count,
                  ending=excluded.ending,
                  updated_at=excluded.updated_at
                """,
                (
                    state.caller_hash,
                    state.active_line,
                    state.oxygen_pct,
                    state.panic_level,
                    state.trust_score,
                    json.dumps(state.unlocked_clues),
                    state.call_count,
                    state.ending,
                    time.time(),
                ),
            )
