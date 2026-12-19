"""Switchboard 1979 — FastAPI + Twilio ConversationRelay Phase 0-1 Server.

Enforces:
  - Spec-compliant ConversationRelay TwiML (`language="en-US"`, `reportInputDuringAgentSpeech="any"`,
    `interruptible="any"`, `welcomeGreetingInterruptible="any"`, `dtmfDetection="true"`,
    `applicationReconnect="true"`, `events="config-updated"`, Deepgram `flux`,
    ElevenLabs + `<Failover><Language code="en-US" ttsProvider="Google" voice="en-US-Chirp3-HD-Aoede" /></Failover>`).
  - Proxy-safe `X-Twilio-Signature` HMAC-SHA1 verification on `/twiml` (fail-closed, 403 on invalid).
  - Short-lived HMAC-SHA256 token authentication on `/ws` plus shutdown & concurrency enforcement.
  - Monotonic `turn_id` + `asyncio.Lock` barge-in cancellation (re-checked inside lock) & history truncation.
  - Real-time DTMF line switching with live `config` TTS voice updates and ending persistence.
  - Hard 240s call cap, 30s silence disconnect (cancels tasks + closes WS), setup timeout, and rate limits.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import urllib.parse
import uuid
import xml.sax.saxutils as saxutils
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response

from app.state import (
    NPCS,
    CallWorldState,
    StateStore,
    hash_caller_id,
    is_deprecated_model,
    is_past_shutdown,
    mint_ws_token,
    resolve_voice_id,
    sanitize_for_speech,
    validate_twilio_signature,
    verify_ws_token,
)

_HTTP_CLIENT: httpx.AsyncClient | None = None
_ACTIVE_CALLS: set[str] = set()
_ACTIVE_TOKENS: set[str] = set()
_RESERVED_SLOTS: dict[str, float] = {}
_CONSUMED_TOKENS: dict[str, float] = {}
_SLOTS_LOCK = asyncio.Lock()
_STORE: StateStore | None = None


@contextlib.asynccontextmanager
async def lifespan(_app: FastAPI):
    global _HTTP_CLIENT
    _HTTP_CLIENT = httpx.AsyncClient(timeout=4.0)
    try:
        yield
    finally:
        if _HTTP_CLIENT is not None:
            await _HTTP_CLIENT.aclose()
            _HTTP_CLIENT = None


app = FastAPI(title="Switchboard 1979", version="0.1.0", lifespan=lifespan)


def get_store() -> StateStore:
    global _STORE
    db_path = os.environ.get("SQLITE_PATH", "./data/switchboard.db")
    if _STORE is None or str(_STORE.db_path) != db_path:
        _STORE = StateStore(db_path)
    return _STORE


def _prune_stale_reservations(now: float) -> None:
    stale = [k for k, exp in _RESERVED_SLOTS.items() if exp < now]
    for k in stale:
        _RESERVED_SLOTS.pop(k, None)
    expired_toks = [k for k, exp in _CONSUMED_TOKENS.items() if exp < now]
    for k in expired_toks:
        _CONSUMED_TOKENS.pop(k, None)


def get_public_base_url(request: Request) -> str:
    configured = (os.environ.get("PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if configured:
        return configured
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "https").split(",")[0].strip()
    host = (request.headers.get("x-forwarded-host") or request.headers.get("host") or request.url.netloc).split(",")[0].strip()
    return f"{proto}://{host}"


def to_ws_url(base_url: str, path_and_query: str) -> str:
    parsed = urllib.parse.urlparse(base_url)
    scheme = "wss" if parsed.scheme.lower() == "https" else "ws"
    return f"{scheme}://{parsed.netloc}{path_and_query}"


def build_conversation_relay_twiml(ws_url: str, welcome_greeting: str, active_line: str = "1") -> str:
    """Builds spec-compliant ConversationRelay TwiML with nested <Failover><Language .../>."""
    npc = NPCS.get(active_line, NPCS["1"])
    voice_id = resolve_voice_id(npc)
    esc_ws = saxutils.quoteattr(ws_url)
    esc_voice = saxutils.quoteattr(voice_id)
    esc_greet = saxutils.quoteattr(welcome_greeting)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        "  <Connect>\n"
        f"    <ConversationRelay url={esc_ws}\n"
        '      language="en-US"\n'
        f"      welcomeGreeting={esc_greet}\n"
        '      welcomeGreetingInterruptible="any"\n'
        '      reportInputDuringAgentSpeech="any"\n'
        '      interruptible="any"\n'
        '      ignoreBackchannel="true"\n'
        '      echoPromptFiltering="true"\n'
        '      dtmfDetection="true"\n'
        '      applicationReconnect="true"\n'
        '      events="config-updated"\n'
        '      transcriptionProvider="Deepgram"\n'
        '      speechModel="flux"\n'
        '      eotThreshold="0.7"\n'
        '      ttsProvider="ElevenLabs"\n'
        f"      voice={esc_voice}\n"
        '      elevenlabsTextNormalization="off">\n'
        "      <Failover>\n"
        '        <Language code="en-US" ttsProvider="Google" voice="en-US-Chirp3-HD-Aoede" />\n'
        "      </Failover>\n"
        "    </ConversationRelay>\n"
        "  </Connect>\n"
        "</Response>"
    )


def build_say_hangup_twiml(message: str) -> str:
    safe_msg = saxutils.escape(message)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f"<Response><Say>{safe_msg}</Say><Hangup /></Response>"
    )


async def generate_npc_reply(
    world: CallWorldState,
    history: list[dict[str, str]],
    user_text: str,
) -> tuple[str, int]:
    """Calls Gemini 3.5 Flash-Lite (`thinking_level="minimal"`) with strict spoken-voice constraints."""
    t0 = time.perf_counter()
    model = (os.environ.get("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
    if is_deprecated_model(model):
        raise RuntimeError(f"Refusing deprecated model: {model}")

    npc = NPCS.get(world.active_line, NPCS["1"])
    api_key = (os.environ.get("GEMINI_API_KEY") or "").strip()
    if not api_key:
        fallback = f"This is {npc.name}. Oxygen is at {int(world.oxygen_pct)} percent. Press two or three to patch another line."
        return sanitize_for_speech(fallback), int((time.perf_counter() - t0) * 1000)

    sys_prompt = (
        f"{npc.persona}\n"
        f"LIVE STATE: oxygen={int(world.oxygen_pct)}%, panic={world.panic_level}, "
        f"trust={world.trust_score}, clues={world.unlocked_clues}, call_number={world.call_count}.\n"
        "VOICE RULES: Respond in 1 to 2 natural spoken English sentences under 35 words. "
        "No markdown, no bullet points, no asterisks. Write numbers as spoken words."
    )
    convo = "\n".join(f"{m['role'].upper()}: {m['text']}" for m in history[-8:])
    full_input = f"{sys_prompt}\n\nRECENT CALL:\n{convo}\nCALLER: {user_text}\n{npc.name.upper()}:"

    payload = {
        "model": model,
        "input": full_input,
        "generation_config": {"thinking_level": "minimal", "max_output_tokens": 90},
        "store": False,
    }
    try:
        client = _HTTP_CLIENT
        if client is not None:
            resp = await client.post(
                "https://generativelanguage.googleapis.com/v1beta/interactions",
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                json=payload,
            )
        else:
            async with httpx.AsyncClient(timeout=4.0) as tmp_client:
                resp = await tmp_client.post(
                    "https://generativelanguage.googleapis.com/v1beta/interactions",
                    headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
                    json=payload,
                )
        if resp.status_code == 200:
            body = resp.json()
            texts: list[str] = []
            for step in body.get("steps") or []:
                if isinstance(step, dict) and step.get("type") in ("model_output", None):
                    for part in step.get("content") or []:
                        if isinstance(part, dict) and part.get("type") == "text" and part.get("text"):
                            texts.append(part["text"])
            raw = " ".join(texts).strip() or str(body.get("output_text") or "").strip()
            if raw:
                return sanitize_for_speech(raw), int((time.perf_counter() - t0) * 1000)
        else:
            print(f"[LLM_WARN] status={resp.status_code} body={resp.text[:160]}", flush=True)
    except Exception as exc:
        print(f"[LLM_ERR] {type(exc).__name__}: {exc}", flush=True)

    fallback = f"Static on the line! This is {npc.name}, oxygen is down to {int(world.oxygen_pct)} percent. Repeat that or press two."
    return sanitize_for_speech(fallback), int((time.perf_counter() - t0) * 1000)


@dataclass
class RelaySession:
    call_sid: str
    world: CallWorldState
    ws: WebSocket
    ws_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    turn_id: int = 0
    active_task: asyncio.Task[Any] | None = None
    history: list[dict[str, str]] = field(default_factory=list)
    last_activity_ts: float = field(default_factory=time.time)
    started_ts: float = field(default_factory=time.time)

    async def send_json_locked(self, payload: dict[str, Any], *, expected_turn_id: int | None = None) -> bool:
        async with self.ws_lock:
            if expected_turn_id is not None and expected_turn_id != self.turn_id:
                return False
            await self.ws.send_text(json.dumps(payload))
            return True

    def handle_interrupt(self, utterance_until_interrupt: str, duration_ms: int) -> None:
        """Truncates or discards the last assistant turn cleanly on barge-in."""
        self.turn_id += 1
        if self.active_task and not self.active_task.done():
            self.active_task.cancel()
        if not self.history or self.history[-1]["role"] != "assistant":
            return
        if duration_ms < 150:
            self.history.pop()
        elif utterance_until_interrupt.strip():
            self.history[-1]["text"] = utterance_until_interrupt.strip()


@app.get("/healthz")
async def healthz() -> JSONResponse:
    return JSONResponse(
        {
            "ok": True,
            "app": "switchboard-1979",
            "active_calls": len(_ACTIVE_CALLS),
            "shutdown_active": is_past_shutdown(),
        }
    )


@app.post("/twiml")
async def twiml_webhook(request: Request) -> Response:
    if is_past_shutdown():
        return Response(
            content=build_say_hangup_twiml(
                "Station Borealis emergency line is now offline following the hackathon judging window. Thank you for calling."
            ),
            media_type="application/xml",
        )

    form = await request.form()
    params = {str(k): str(v) for k, v in form.multi_items()}

    # Fail-closed boolean check: only explicit false/0/no disables signature check
    verify_raw = (os.environ.get("VERIFY_TWILIO_SIGNATURE") or "true").strip().lower()
    verify_sig = verify_raw not in {"false", "0", "no"}
    if verify_sig:
        auth_token = (os.environ.get("TWILIO_AUTH_TOKEN") or "").strip()
        sig = request.headers.get("x-twilio-signature") or ""
        ext_url = f"{get_public_base_url(request)}{request.url.path}"
        if request.url.query:
            ext_url = f"{ext_url}?{request.url.query}"
        if not validate_twilio_signature(auth_token, ext_url, params, sig):
            raise HTTPException(status_code=403, detail="Invalid X-Twilio-Signature")

    max_concurrent = int(os.environ.get("MAX_CONCURRENT_CALLS", "2"))
    max_duration = int(os.environ.get("MAX_CALL_DURATION_SEC", "240"))
    caller = params.get("From", "anonymous")
    caller_hash = hash_caller_id(caller)
    token = mint_ws_token(caller_hash, ttl_sec=max_duration + 60)

    async with _SLOTS_LOCK:
        now = time.time()
        _prune_stale_reservations(now)
        if (len(_ACTIVE_CALLS) + len(_RESERVED_SLOTS)) >= max_concurrent:
            return Response(
                content=build_say_hangup_twiml("All emergency switchboard trunks are currently busy. Please call back in a moment."),
                media_type="application/xml",
            )
        _RESERVED_SLOTS[token] = now + 30.0

    store = get_store()
    try:
        allowed, reason = store.check_and_record_rate_limit(
            caller_hash,
            max_per_hour=int(os.environ.get("MAX_CALLS_PER_HOUR_PER_CALLER", "3")),
            max_per_day_global=int(os.environ.get("MAX_CALLS_PER_DAY_GLOBAL", "25")),
        )
        if not allowed:
            async with _SLOTS_LOCK:
                _RESERVED_SLOTS.pop(token, None)
            return Response(
                content=build_say_hangup_twiml(f"Switchboard rate limit reached ({reason}). Please try again later."),
                media_type="application/xml",
            )
        world, returning = store.load_or_create(caller_hash)
    except Exception:
        async with _SLOTS_LOCK:
            _RESERVED_SLOTS.pop(token, None)
        raise
    npc = NPCS.get(world.active_line, NPCS["1"])
    greeting = (
        f"You called back! This is {npc.name} on line {world.active_line}. Oxygen is at {int(world.oxygen_pct)} percent. Talk to me or press one, two, or three."
        if returning
        else "Emergency switchboard, Station Borealis, nineteen seventy nine. Water is rising on Deck C. Press two for the engine room, three for cipher, or speak now."
    )
    ws_url = to_ws_url(get_public_base_url(request), f"/ws?token={urllib.parse.quote(token, safe='')}")
    return Response(
        content=build_conversation_relay_twiml(ws_url, greeting, active_line=world.active_line),
        media_type="application/xml",
    )


@app.websocket("/ws")
async def conversation_relay_ws(ws: WebSocket) -> None:
    if is_past_shutdown():
        await ws.close(code=1008, reason="Service offline")
        return

    token = ws.query_params.get("token", "")
    token_caller_hash = verify_ws_token(token)
    if not token_caller_hash:
        await ws.close(code=1008, reason="Unauthorized WebSocket token")
        return

    max_concurrent = int(os.environ.get("MAX_CONCURRENT_CALLS", "2"))
    max_duration = int(os.environ.get("MAX_CALL_DURATION_SEC", "240"))
    slot_key = uuid.uuid4().hex
    async with _SLOTS_LOCK:
        now = time.time()
        _prune_stale_reservations(now)
        had_reservation = _RESERVED_SLOTS.pop(token, None) is not None
        if not had_reservation:
            # Allow Twilio `applicationReconnect="true"` ONLY if token was legitimately consumed
            # earlier, no live socket currently holds it, and WS upgrade carries a valid Twilio signature.
            is_valid_reconnect = False
            if token in _CONSUMED_TOKENS and token not in _ACTIVE_TOKENS:
                auth_token = (os.environ.get("TWILIO_AUTH_TOKEN") or "").strip()
                sig = ws.headers.get("x-twilio-signature") or ""
                ws_base = (os.environ.get("PUBLIC_BASE_URL") or "").strip().rstrip("/")
                if ws_base and auth_token and sig:
                    ext_ws_url = to_ws_url(ws_base, f"{ws.url.path}?{ws.url.query}" if ws.url.query else ws.url.path)
                    ext_https_url = f"{ws_base}{ws.url.path}" + (f"?{ws.url.query}" if ws.url.query else "")
                    is_valid_reconnect = validate_twilio_signature(auth_token, ext_ws_url, {}, sig) or validate_twilio_signature(
                        auth_token, ext_https_url, {}, sig
                    )
            if not is_valid_reconnect:
                await ws.close(code=1008, reason="Token already consumed or unreserved")
                return
        if len(_ACTIVE_CALLS) >= max_concurrent:
            await ws.close(code=1008, reason="Max concurrent calls reached")
            return
        _CONSUMED_TOKENS[token] = now + max_duration + 60.0
        _ACTIVE_TOKENS.add(token)
        _ACTIVE_CALLS.add(slot_key)

    await ws.accept()
    max_silence = int(os.environ.get("MAX_SILENCE_SEC", "30"))
    store = get_store()
    session: RelaySession | None = None
    ticker_task: asyncio.Task[Any] | None = None

    async def terminate_call(sess: RelaySession, closing_text: str) -> None:
        sess.turn_id += 1
        if sess.active_task and not sess.active_task.done():
            sess.active_task.cancel()
        with contextlib.suppress(Exception):
            await sess.send_json_locked({"type": "text", "token": closing_text, "last": True})
            await sess.send_json_locked({"type": "end"})
        with contextlib.suppress(Exception):
            await ws.close(code=1000)

    async def world_ticker(sess: RelaySession) -> None:
        while True:
            await asyncio.sleep(1.0)
            sess.world.tick_one_second()
            now = time.time()
            if (now - sess.started_ts) >= max_duration:
                await terminate_call(sess, "Maximum emergency line duration reached. Disconnecting now.")
                return
            if (now - sess.last_activity_ts) >= max_silence:
                await terminate_call(sess, "No response detected on the line. Closing the circuit.")
                return

    async def respond_turn(sess: RelaySession, my_turn_id: int, prompt_text: str) -> None:
        try:
            reply_text, ttfa_ms = await generate_npc_reply(sess.world, sess.history, prompt_text)
            sent = await sess.send_json_locked(
                {"type": "text", "token": reply_text, "last": True},
                expected_turn_id=my_turn_id,
            )
            if not sent:
                return
            sess.history.append({"role": "user", "text": prompt_text})
            sess.history.append({"role": "assistant", "text": reply_text})
            sess.world.trust_score = min(100, sess.world.trust_score + 4)
            print(f"[TTFA] call={sess.call_sid} line={sess.world.active_line} ttfa_ms={ttfa_ms}", flush=True)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            print(f"[TURN_ERR] {type(exc).__name__}: {exc}", flush=True)
            with contextlib.suppress(Exception):
                await sess.send_json_locked(
                    {"type": "text", "token": "Line interference detected. Please repeat or press two.", "last": True},
                    expected_turn_id=my_turn_id,
                )

    try:
        while True:
            # Enforce setup arrival within 10s so uninitialized sockets cannot leak slots
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=10.0 if session is None else max_silence + 5.0)
            except asyncio.TimeoutError:
                await ws.close(code=1000, reason="Idle or setup timeout")
                break

            try:
                msg = json.loads(raw)
            except ValueError:
                print(f"[WS_WARN] non-JSON frame ignored: {raw[:120]}", flush=True)
                continue
            if not isinstance(msg, dict):
                continue

            mtype = msg.get("type")

            if mtype == "setup":
                call_sid = str(msg.get("callSid") or f"sim-{int(time.time())}")
                world, _ = store.load_or_create(token_caller_hash)
                session = RelaySession(call_sid=call_sid, world=world, ws=ws)
                ticker_task = asyncio.create_task(world_ticker(session))

            elif mtype == "prompt" and session is not None:
                prompt_text = str(msg.get("voicePrompt") or "").strip()
                if not prompt_text:
                    continue
                session.last_activity_ts = time.time()
                session.turn_id += 1
                if session.active_task and not session.active_task.done():
                    session.active_task.cancel()
                my_tid = session.turn_id
                session.active_task = asyncio.create_task(respond_turn(session, my_tid, prompt_text))

            elif mtype == "interrupt" and session is not None:
                session.last_activity_ts = time.time()
                utterance = str(msg.get("utteranceUntilInterrupt") or "")
                try:
                    dur_ms = int(msg.get("durationUntilInterruptMs") or 0)
                except (ValueError, TypeError):
                    dur_ms = 0
                session.handle_interrupt(utterance, dur_ms)

            elif mtype == "dtmf" and session is not None:
                session.last_activity_ts = time.time()
                digit = str(msg.get("digit") or "")
                switched, announcement = session.world.apply_dtmf(digit)
                session.turn_id += 1
                if session.active_task and not session.active_task.done():
                    session.active_task.cancel()
                if switched:
                    npc = NPCS[session.world.active_line]
                    await session.send_json_locked(
                        {
                            "type": "config",
                            "ttsProvider": "ElevenLabs",
                            "voice": resolve_voice_id(npc),
                        }
                    )
                if announcement:
                    session.history.append({"role": "assistant", "text": announcement})
                    await session.send_json_locked({"type": "text", "token": announcement, "last": True})
                if session.world.ending == "escaped_override_472":
                    store.save(session.world)
                    await session.send_json_locked({"type": "end"})
                    await ws.close(code=1000)
                    break

            elif mtype == "error":
                print(f"[RELAY_ERROR] {msg}", flush=True)
    except WebSocketDisconnect:
        pass
    finally:
        if ticker_task and not ticker_task.done():
            ticker_task.cancel()
        if session is not None:
            if session.active_task and not session.active_task.done():
                session.active_task.cancel()
            store.save(session.world)
        async with _SLOTS_LOCK:
            _ACTIVE_CALLS.discard(slot_key)
            _ACTIVE_TOKENS.discard(token)
