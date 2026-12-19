# Switchboard 1979

**A Voice-First Interactive Cold-War Mystery built on Twilio ConversationRelay, DTMF Line Patching, Live TTS Voice Switching, and Gemini 3.5 Flash-Lite.**

Built for **Twilio Voice AI Hackathon (Track 2: The Voice-First NPC)**.

## Core Features (Phase 0–1 Foundation)
- **Twilio ConversationRelay TwiML**: `reportInputDuringAgentSpeech="any"`, `interruptible="any"`, `dtmfDetection="true"`, `applicationReconnect="true"`, Deepgram `flux`, ElevenLabs Flash + Google Chirp3-HD `<Failover>`.
- **Real-Time DTMF Line Patching & Dynamic Voice Swap**: Press `1` (Maren, Night Operator), `2` (Chief Kovacs, Engine Room), or `3` (Dr. Vance, Cipher Officer) to switch NPC persona and ElevenLabs voice mid-call via `config` frames; enter `4-7-2` to trigger the bulkhead override.
- **Barge-In & History Integrity**: Monotonic `turn_id` + `asyncio.Lock` cancellation; discards assistant turns interrupted under `150ms` or truncates to `utteranceUntilInterrupt`.
- **Cross-Call Caller Memory**: Hashed Caller ID persistence in SQLite (WAL mode on Fly.io persistent volume).
- **Safety & Cost Guardrails**: Proxy-aware `X-Twilio-Signature` HMAC-SHA1 verification (HTTP 403 on invalid signature), 240s hard call cap, 30s silence disconnect, concurrent=2 / hourly=3 / daily=25 limits, and post-judging auto-shutdown.

## Quick Local Run (Phase 0 Smoke Test)
```bash
cp .env.example .env
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
```
Expose port `8080` via `ngrok http --url=your-static-domain.ngrok-free.app 8080`, set `PUBLIC_BASE_URL` in `.env`, and configure your Twilio US (`+1`) Voice webhook to `POST https://your-static-domain.ngrok-free.app/twiml`.

## Unit Tests
```bash
python -m unittest discover -s tests -v
```

## License
MIT — see [LICENSE](LICENSE).
