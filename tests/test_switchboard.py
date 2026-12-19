"""Unit tests for Switchboard 1979 Phase 0-1 core logic (no live Twilio credits required)."""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import hmac
import importlib.util
import os
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from app.state import (
    NPCS,
    CallWorldState,
    StateStore,
    hash_caller_id,
    is_deprecated_model,
    is_past_shutdown,
    mint_ws_token,
    sanitize_for_speech,
    validate_twilio_signature,
    verify_ws_token,
)

HAS_FASTAPI = importlib.util.find_spec("fastapi") is not None


class TestSwitchboardCore(unittest.TestCase):
    def test_hmac_twilio_signature_and_ws_tokens(self) -> None:
        token = "test_secret_token"
        url = "https://switchboard-1979.fly.dev/twiml"
        params = {"From": "+15550001111", "CallSid": "CA123"}
        payload = url + "CallSidCA123From+15550001111"
        sig = base64.b64encode(hmac.new(token.encode(), payload.encode(), hashlib.sha1).digest()).decode()
        self.assertTrue(validate_twilio_signature(token, url, params, sig))
        self.assertFalse(validate_twilio_signature(token, url, params, "bad-signature"))
        self.assertFalse(validate_twilio_signature(token, "http://internal/twiml", params, sig))

        # Signed short-lived WS tokens
        ch = hash_caller_id("+15550001111")
        ws_tok = mint_ws_token(ch, ttl_sec=60, now_ts=1_800_000_000)
        self.assertEqual(verify_ws_token(ws_tok, now_ts=1_800_000_030), ch)
        self.assertIsNone(verify_ws_token(ws_tok, now_ts=1_800_000_061))  # expired
        self.assertIsNone(verify_ws_token(ws_tok + "x", now_ts=1_800_000_010))  # tampered

    def test_dtmf_line_switching_override_and_no_prompt_leakage(self) -> None:
        # Ensure Dr. Vance does not leak the full 3-digit code alone
        self.assertNotIn("four seven two", NPCS["3"].persona.lower())

        st = CallWorldState(caller_hash="abc")
        switched, msg = st.apply_dtmf("2")
        self.assertTrue(switched)
        self.assertEqual(st.active_line, "2")
        self.assertIn("Kovacs", msg)

        switched_same, _ = st.apply_dtmf("2")
        self.assertFalse(switched_same)

        st.apply_dtmf("4")
        st.apply_dtmf("7")
        _, esc_msg = st.apply_dtmf("2")
        self.assertEqual(st.ending, "escaped_override_472")
        self.assertIn("override_472", st.unlocked_clues)
        self.assertIn("four seven two", esc_msg.lower())

    def test_sqlite_wal_persistence_ending_and_rate_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = StateStore(str(Path(td) / "test.db"))
            self.assertEqual(store.journal_mode(), "wal")

            ch = hash_caller_id("+15551234567")
            st1, returning1 = store.load_or_create(ch)
            self.assertFalse(returning1)
            st1.active_line = "2"
            st1.oxygen_pct = 62.5
            st1.unlocked_clues.append("clue_pressure")
            st1.ending = "escaped_override_472"
            store.save(st1)

            st2, returning2 = store.load_or_create(ch)
            self.assertTrue(returning2)
            self.assertEqual(st2.active_line, "2")
            self.assertEqual(st2.call_count, 2)
            self.assertEqual(st2.oxygen_pct, 62.5)
            self.assertEqual(st2.ending, "escaped_override_472")
            self.assertIn("clue_pressure", st2.unlocked_clues)

            # Hourly rate limit (3/hr) + Global daily limit (5/day for test)
            t0 = 1_800_000_000.0
            for _ in range(3):
                ok, _ = store.check_and_record_rate_limit(ch, max_per_hour=3, max_per_day_global=5, now_ts=t0)
                self.assertTrue(ok)
            ok4, reason4 = store.check_and_record_rate_limit(ch, max_per_hour=3, max_per_day_global=5, now_ts=t0 + 10)
            self.assertFalse(ok4)
            self.assertEqual(reason4, "caller_hourly_limit")

            # Another caller hits global daily cap (total 5)
            ch2 = hash_caller_id("+15559998888")
            for _ in range(2):
                ok, _ = store.check_and_record_rate_limit(ch2, max_per_hour=3, max_per_day_global=5, now_ts=t0 + 20)
                self.assertTrue(ok)
            ok_global, reason_global = store.check_and_record_rate_limit(
                ch2, max_per_hour=3, max_per_day_global=5, now_ts=t0 + 30
            )
            self.assertFalse(ok_global)
            self.assertEqual(reason_global, "global_daily_limit")

    def test_deprecated_models_sanitizer_and_shutdown_fail_closed(self) -> None:
        self.assertTrue(is_deprecated_model("gpt-4o-mini"))
        self.assertTrue(is_deprecated_model("gpt-4o-mini-2024-07-18"))
        self.assertTrue(is_deprecated_model("gemini-2.5-flash"))
        self.assertTrue(is_deprecated_model("gemini-2.5-flash-preview-09"))
        self.assertFalse(is_deprecated_model("gemini-3.5-flash-lite"))

        raw = "**Alert!** - Check `deck C` [immediately] and *hold* the line."
        clean = sanitize_for_speech(raw, max_words=10)
        self.assertNotIn("*", clean)
        self.assertNotIn("`", clean)
        self.assertNotIn("[", clean)
        self.assertLessEqual(len(clean.split()), 10)

        # Normal timestamps (including naive UTC)
        self.assertFalse(is_past_shutdown(dt.datetime(2027, 2, 10, 0, 0, tzinfo=dt.timezone.utc)))
        self.assertFalse(is_past_shutdown(dt.datetime(2027, 2, 10, 0, 0)))
        self.assertTrue(is_past_shutdown(dt.datetime(2027, 2, 18, 0, 0, tzinfo=dt.timezone.utc)))

        # Unparseable AUTO_SHUTDOWN_UTC must fail closed (True)
        old = os.environ.get("AUTO_SHUTDOWN_UTC")
        try:
            os.environ["AUTO_SHUTDOWN_UTC"] = "not-a-date"
            self.assertTrue(is_past_shutdown(dt.datetime(2026, 12, 19, 0, 0, tzinfo=dt.timezone.utc)))
        finally:
            if old is None:
                os.environ.pop("AUTO_SHUTDOWN_UTC", None)
            else:
                os.environ["AUTO_SHUTDOWN_UTC"] = old

    @unittest.skipUnless(HAS_FASTAPI, "fastapi not installed in this Python interpreter")
    def test_main_twiml_xml_schema_and_barge_in(self) -> None:
        from app.main import RelaySession, build_conversation_relay_twiml, to_ws_url

        ws_url = to_ws_url("HTTPS://switchboard-1979.fly.dev", "/ws?token=abc")
        self.assertEqual(ws_url, "wss://switchboard-1979.fly.dev/ws?token=abc")

        xml_str = build_conversation_relay_twiml(ws_url, 'Hello & "welcome"', active_line="2")
        root = ET.fromstring(xml_str)
        relay = root.find(".//ConversationRelay")
        self.assertIsNotNone(relay)
        assert relay is not None
        self.assertEqual(relay.attrib["language"], "en-US")
        self.assertEqual(relay.attrib["reportInputDuringAgentSpeech"], "any")
        self.assertEqual(relay.attrib["interruptible"], "any")
        self.assertEqual(relay.attrib["dtmfDetection"], "true")
        self.assertEqual(relay.attrib["applicationReconnect"], "true")
        self.assertEqual(relay.attrib["events"], "config-updated")
        self.assertEqual(relay.attrib["ttsProvider"], "ElevenLabs")

        failover_lang = relay.find("./Failover/Language")
        self.assertIsNotNone(failover_lang)
        assert failover_lang is not None
        self.assertEqual(failover_lang.attrib["code"], "en-US")
        self.assertEqual(failover_lang.attrib["ttsProvider"], "Google")
        self.assertEqual(failover_lang.attrib["voice"], "en-US-Chirp3-HD-Aoede")

        # Barge-in history truncation and <150ms discard
        sess = RelaySession(call_sid="CA_TEST", world=CallWorldState(caller_hash="x"), ws=None)  # type: ignore[arg-type]
        sess.history.append({"role": "assistant", "text": "Full long sentence spoken by operator."})
        sess.handle_interrupt("Full long", 400)
        self.assertEqual(sess.turn_id, 1)
        self.assertEqual(sess.history[-1]["text"], "Full long")
        sess.handle_interrupt("Ful", 100)
        self.assertEqual(sess.turn_id, 2)
        self.assertEqual(len(sess.history), 0)

    @unittest.skipUnless(HAS_FASTAPI, "fastapi not installed in this Python interpreter")
    def test_twiml_403_and_ws_token_replay_rejected(self) -> None:
        from fastapi.testclient import TestClient
        import app.main as m

        with tempfile.TemporaryDirectory() as td:
            old_env = {k: os.environ.get(k) for k in ("SQLITE_PATH", "TWILIO_AUTH_TOKEN", "PUBLIC_BASE_URL", "VERIFY_TWILIO_SIGNATURE")}
            try:
                os.environ["SQLITE_PATH"] = str(Path(td) / "http_test.db")
                os.environ["TWILIO_AUTH_TOKEN"] = "unit_test_auth_token"
                os.environ["PUBLIC_BASE_URL"] = "https://switchboard-1979.fly.dev"
                os.environ["VERIFY_TWILIO_SIGNATURE"] = "true"
                m._STORE = None
                m._ACTIVE_CALLS.clear()
                m._RESERVED_SLOTS.clear()
                m._CONSUMED_TOKENS.clear()

                with TestClient(m.app) as client:
                    # Invalid Twilio signature -> 403
                    r_bad = client.post("/twiml", data={"From": "+15551112222"}, headers={"X-Twilio-Signature": "invalid"})
                    self.assertEqual(r_bad.status_code, 403)

                    # Valid Twilio signature -> 200 TwiML with minted token
                    params = {"From": "+15551112222", "CallSid": "CA999"}
                    url = "https://switchboard-1979.fly.dev/twiml"
                    payload = url + "CallSidCA999From+15551112222"
                    sig = base64.b64encode(hmac.new(b"unit_test_auth_token", payload.encode(), hashlib.sha1).digest()).decode()
                    r_ok = client.post("/twiml", data=params, headers={"X-Twilio-Signature": sig})
                    self.assertEqual(r_ok.status_code, 200)
                    root = ET.fromstring(r_ok.text)
                    relay = root.find(".//ConversationRelay")
                    assert relay is not None
                    ws_path = relay.attrib["url"].split("switchboard-1979.fly.dev", 1)[1]

                    # First WS connection succeeds
                    with client.websocket_connect(ws_path) as ws:
                        ws.send_json({"type": "setup", "callSid": "CA999", "from": "+15551112222"})
                        ws.send_json({"type": "dtmf", "digit": "2"})
                        cfg = ws.receive_json()
                        self.assertEqual(cfg["type"], "config")
                        txt = ws.receive_json()
                        self.assertIn("Kovacs", txt["token"])

                    # Replaying the exact same token without valid Twilio signature must be rejected
                    with self.assertRaises(Exception):
                        with client.websocket_connect(ws_path):
                            pass

                    # Authenticated Twilio applicationReconnect with valid X-Twilio-Signature succeeds
                    ext_ws_url = f"wss://switchboard-1979.fly.dev{ws_path}"
                    recon_sig = base64.b64encode(
                        hmac.new(b"unit_test_auth_token", ext_ws_url.encode(), hashlib.sha1).digest()
                    ).decode()
                    with client.websocket_connect(ws_path, headers={"X-Twilio-Signature": recon_sig}) as ws2:
                        ws2.send_json({"type": "setup", "callSid": "CA999", "from": "+15551112222"})
                        ws2.send_json({"type": "dtmf", "digit": "*"})
                        status_msg = ws2.receive_json()
                        self.assertIn("Status report", status_msg["token"])
            finally:
                m._STORE = None
                m._ACTIVE_CALLS.clear()
                m._ACTIVE_TOKENS.clear()
                m._RESERVED_SLOTS.clear()
                m._CONSUMED_TOKENS.clear()
                for k, v in old_env.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
