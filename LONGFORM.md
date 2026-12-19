# Long-form TTS API (continuous playback)

HTTP and WebSocket reference for the long-form streaming endpoint of this CosyVoice server
(page **Long text with continuous playback** at `/longform`). It is written for developers
connecting **any** external service — no knowledge of this repository is required.

One API call turns a long text into raw PCM audio. The server splits the text into segments,
synthesizes ahead of playback, and streams audio to the client while it is still generating,
so playback of very long texts starts after the first segment instead of after the whole text.

```
Client                                Server
  │  GET  /longform/options             │  voices, modes, limits, defaults
  │  POST /longform/sessions            │  validates the request, prepares the voice,
  │◀──────────── session_id ────────────┤  plans segments (no audio yet)
  │  WS   /ws/longform/{session_id}     │
  │◀────────── started (JSON) ──────────┤  sample rate, segment count, settings
  │◀────────── segment (JSON) ──────────┤  segment N is being synthesized
  │◀────────── audio (binary PCM) ──────┤  raw PCM16 frames, variable size
  │────────── credit (JSON) ───────────▶│  client reports played seconds
  │◀────────── done (JSON) ─────────────┤
```

- **Base URL** in this setup: `http://127.0.0.1:50000` (launched by `start-cosyvoice.cmd`).
  The same routes are exposed by `runtime/python/fastapi/server.py` on its own port.
- **No authentication.** The server trusts local network callers; do not expose it publicly.
- All `POST` bodies are `multipart/form-data`. Text fields are UTF-8.

---

## Table of contents

1. [Quick start](#1-quick-start)
2. [Choosing a voice](#2-choosing-a-voice)
3. [Request parameters](#3-request-parameters)
4. [`GET /longform/options`](#4-get-longformoptions)
5. [`POST /longform/sessions`](#5-post-longformsessions)
6. [WebSocket protocol](#6-websocket-protocol)
7. [Flow control (credits)](#7-flow-control-credits)
8. [`POST /longform/stream`](#8-post-longformstream)
9. [`POST /longform/default-voice`](#9-post-longformdefault-voice)
10. [Audio format](#10-audio-format)
11. [Errors](#11-errors)
12. [Limits and behaviour](#12-limits-and-behaviour)
13. [Playback buffering guide](#13-playback-buffering-guide)
14. [Complete client examples](#14-complete-client-examples)
15. [Integration checklist](#15-integration-checklist)

---

## 1. Quick start

Three calls are enough to get audio. `curl` (ships with Windows 10+) is used below;
WebSocket frames need a real WebSocket client — see [examples](#14-complete-client-examples).

```bash
# 1. What voices and modes are available?
curl http://127.0.0.1:50000/longform/options

# 2. Create a session (validates the request, plans segments, prepares the voice)
curl -X POST http://127.0.0.1:50000/longform/sessions \
  -F tts_text="Привет! Это проверка синтеза длинного текста." \
  -F mode=zero_shot \
  -F spk_id=test2

# 3. Connect a WebSocket client to
#    ws://127.0.0.1:50000/ws/longform/{session_id}
#    and read JSON events + binary PCM frames.
```

Tips for non-Latin text from a Windows console: pass long or non-ASCII text via a file or
your HTTP library, not inline in `cmd`. `curl.exe` on Windows uses the console codepage for
inline arguments; PowerShell 5.1 may mangle UTF-8 too. From code, libraries send UTF-8.

---

## 2. Choosing a voice

The voice is selected by `mode` plus one of the voice sources. All voices are mono clips
managed by the server (see `saved_voices` in [`GET /longform/options`](#4-get-longformoptions)).

| `mode` | Meaning | Voice source | Extra fields |
|---|---|---|---|
| `zero_shot` | Clone the voice | saved voice via `spk_id`, **or** an uploaded clip | clip path: `prompt_wav` + `prompt_text` |
| `cross_lingual` | Clone the voice across languages | saved voice via `spk_id`, **or** an uploaded clip | clip path: `prompt_wav` only |
| `instruct2` | Follow a natural-language instruction (`voice: …`) | uploaded clip only | `instruct_text`, `prompt_wav` |
| `instruct` | Instruction + pretrained voice (non-v3 models only) | pretrained voice via `spk_id` | `instruct_text` |
| `sft` | Pretrained voice (only if the model ships any) | pretrained voice via `spk_id` | — |

On CosyVoice3 models (this deployment: `Fun-CosyVoice3-0.5B`) `instruct` is accepted and
treated as `instruct2`.

**Saved voice** (`spk_id` = a name from `saved_voices`): the server reuses the stored voice
profile; `prompt_wav` / `prompt_text` are not needed. Works in `zero_shot` and `cross_lingual`.

**Uploaded clip** (`prompt_wav` = an audio file; optional `prompt_text` = its exact
transcript, required for `zero_shot`): requirements — at least 16 000 Hz sample rate, longer
than 0 and at most 30 seconds. Extensions `.wav .flac .mp3 .ogg .m4a` are accepted.
The profile is extracted once per session and discarded afterwards (never persisted).

**Default voice.** If the server has a default saved voice configured
([`POST /longform/default-voice`](#9-post-longformdefault-voice)), then in `zero_shot` /
`cross_lingual` an empty `spk_id` **always** resolves to it — even if `prompt_wav` was
uploaded. Send `default_voice=off` to opt out per request and use the uploaded clip.
Precedence summary for `zero_shot` / `cross_lingual`:

| `spk_id` | `default_voice` field | Default configured | Voice used |
|---|---|---|---|
| name | any | yes/no | that saved voice |
| empty | `auto` (default) | yes | **the default voice** (uploaded clip ignored) |
| empty | `auto` (default) | no | uploaded clip (400 if none) |
| empty | `off` | yes/no | uploaded clip (400 if none) |

`instruct2` always requires an uploaded clip; the default voice does not apply to it.

CosyVoice3 prompt prefixes (`You are a helpful assistant.<|endofprompt|>` and instruction
wrappers) are added by the server automatically. Send plain text.

---

## 3. Request parameters

Same fields for `POST /longform/sessions` and `POST /longform/stream`.
All are optional unless marked; **an empty string means "use the default"** — omit the field
entirely to do the same.

| Field | Type | Default | Range | Purpose |
|---|---|---|---|---|
| `tts_text` | text | — **required** | non-empty | Text to synthesize. Normalized and split into segments by the server. |
| `mode` | text | `zero_shot` | see table above | Synthesis mode (case-insensitive). |
| `spk_id` | text | *(empty)* | — | Saved / pretrained voice name. Empty = no voice selected. |
| `prompt_text` | text | *(empty)* | — | Exact transcript of `prompt_wav` (required for `zero_shot` with a clip). |
| `instruct_text` | text | *(empty)* | — | Instruction, required for `instruct2` / `instruct`. |
| `prompt_wav` | file | *(none)* | ≤ 30 s, ≥ 16 kHz | Reference clip (`zero_shot`, `cross_lingual`, `instruct2`). |
| `default_voice` | text | `auto` | `auto` \| `off` | `off` disables the server-side default voice for this request. |
| `seed` | int | random | 0…2147483647 | Random seed. **Omit for a random seed**; the used value is returned in `settings.seed`. |
| `lead_seconds` | float | 90 | 1…120 | Initial synthesis credit in seconds of audio (see [flow control](#7-flow-control-credits)). |
| `target_tokens` | int | 120 | 32…240 | Segment size in LLM speech tokens. Larger = better prosody context, slower first audio. |
| `boundary_overlap_ms` | float | 10 | 0…50 | Crossfade between segments in milliseconds. 0 disables. |
| `flow_steps` | int | adaptive | 4…10 | Fixed flow-matching steps. Adaptive mode runs 10 and temporarily drops to 6 after a client underrun. |
| `top_p` | float | model value | 0.05…1 | LLM nucleus sampling (CosyVoice3, non-vLLM only). |
| `top_k` | int | model value | 1…100 | LLM top-k sampling (CosyVoice3, non-vLLM only). |
| `win_size` | int | model value | 1…50 | Repetition-detection window (CosyVoice3, non-vLLM only). |
| `tau_r` | float | model value | 0…1 | Repetition threshold; 0 disables (CosyVoice3, non-vLLM only). |

Sampling overrides on a backend that does not support them (vLLM, non-v3 models) fail with
400 — check `sampling_supported` in `/longform/options` first.

---

## 4. `GET /longform/options`

`curl http://127.0.0.1:50000/longform/options`

```json
{
  "modes": [
    {"value": "zero_shot", "label": "Zero-shot voice cloning"},
    {"value": "cross_lingual", "label": "Cross-language voice cloning"},
    {"value": "instruct2", "label": "Natural-language control"}
  ],
  "pretrained_voices": [],
  "saved_voices": ["test", "test2", "test3"],
  "default_voice": "test3",
  "is_cosyvoice3": true,
  "defaults": {
    "seed": 9999,
    "flow_steps": 6,
    "target_tokens": 120,
    "boundary_overlap_ms": 10.0,
    "sampling": {"top_p": 0.8, "top_k": 25, "win_size": 10, "tau_r": 0.1}
  },
  "limits": {
    "target_tokens": {"min": 32, "max": 240, "step": 1},
    "boundary_overlap_ms": {"min": 0.0, "max": 50.0, "step": 1},
    "top_p": {"min": 0.05, "max": 1.0, "step": 0.01},
    "top_k": {"min": 1, "max": 100, "step": 1},
    "win_size": {"min": 1, "max": 50, "step": 1},
    "tau_r": {"min": 0.0, "max": 1.0, "step": 0.01}
  },
  "seed_range": {"min": 0, "max": 2147483647},
  "sampling_supported": true,
  "model": {"precision": "fp16", "tensorrt": false, "vllm": false}
}
```

- `modes` — what this model can do; `sft` appears only when pretrained voices exist.
- `pretrained_voices` / `saved_voices` — valid `spk_id` values. Saved voices are user-cloned
  profiles; `pretrained_voices` is usually empty on this model.
- `default_voice` — the configured default saved voice, `""` if none
  (see [`POST /longform/default-voice`](#9-post-longformdefault-voice)).
- `defaults.sampling` — the values actually configured on the LLM; empty `{}` (and
  `sampling_supported: false`) means sampling overrides are unavailable.
- `model` — read-only backend info; `vllm: true` also disables sampling overrides.

The exact values shown above were captured from a live server; voice lists vary per machine.

---

## 5. `POST /longform/sessions`

Prepares everything and returns **without synthesizing**. Response:

```json
{
  "session_id": "rkb9unlWavZ4Ys3PVPODRHCh",
  "sample_rate": 24000,
  "segments": 1,
  "lead_seconds": 90.0,
  "spk_id": "test2",
  "settings": {
    "seed": 1252135294,
    "flow_steps": null,
    "target_tokens": 120,
    "boundary_overlap_ms": 10.0,
    "sampling": {"top_p": null, "top_k": null, "win_size": null, "tau_r": null}
  }
}
```

- `spk_id` — the voice **actually** applied: your `spk_id`, the server-side default voice,
  or a throwaway profile id (`longform-…`) when an uploaded clip was used.
- `settings.seed` — the seed really used (random if you omitted one); pass it back to
  reproduce the same generation.
- `segments` — planned segment count; `sample_rate` — PCM sample rate of the audio.

Session lifecycle:

- A session is **single-use**: exactly one WebSocket connection can claim it. A second
  attempt is rejected (HTTP 409 would apply to `claim` semantics; over WebSocket the server
  closes with code **4409**).
- An unclaimed session is discarded after **15 minutes** of idleness; a discarded or
  completed session id returns close code **4404**.
- Synthesis does **not** start until you connect to the WebSocket (or use
  [`POST /longform/stream`](#8-post-longformstream)).

---

## 6. WebSocket protocol

Connect to `ws://127.0.0.1:50000/ws/longform/{session_id}` (binary frames enabled).
The server then interleaves two frame kinds:

**Binary frames** — raw audio, PCM16 LE, mono, no headers. Frame size is variable and not
aligned to anything; **concatenate every binary frame in arrival order** to get the full
audio. The order always matches the text order.

**Text frames** — one JSON object each:

| Event | Meaning |
|---|---|
| `{"type":"started","sample_rate":24000,"segments":12,"settings":{…}}` | First event. Echoes the session response; `settings` is the resolved settings object. |
| `{"type":"segment","state":"start","index":0,"text":"…","fast":false,"flow_steps":10}` | The server began synthesizing segment `index`; `text` is its normalized text. `fast: true` means temporary reduced quality after an underrun. |
| `{"type":"segment","state":"end","index":0}` | Segment finished. |
| `{"type":"done"}` | All segments synthesized and queued. The client may still be playing buffered audio. |
| `{"type":"error","message":"Speech synthesis failed for this text."}` | Fatal synthesis failure; no more audio. |
| `{"type":"cancelled"}` | The generation was cancelled (client `cancel`, disconnect, or timeout). |

Close codes: **4404** — session not found (unknown, expired, or already finished);
**4409** — session already claimed. After `done`, `error`, or `cancelled` the server closes
the socket itself; treat a close right after a terminal event as normal.

**Client → server commands** (JSON text frames; the server ignores unknown or malformed ones):

| Command | Meaning |
|---|---|
| `{"type":"credit","seconds":1.5}` | Reports played/accepted audio seconds; grows the synthesis budget (see below). |
| `{"type":"underrun"}` | The player ran out of buffered audio; enables temporary fast mode (6 flow steps). |
| `{"type":"pause"}` / `{"type":"resume"}` | Suspend/resume synthesis without disconnecting. |
| `{"type":"cancel"}` | Stop generating; the server finishes the current model call, then emits `cancelled` and closes. |

---

## 7. Flow control (credits)

The server never synthesizes arbitrarily far ahead. The session starts with a budget of
`lead_seconds` (default **90**, clamp 1…120) **seconds of audio**:

- every emitted audio frame decreases the budget by its duration;
- every `credit` command increases it — up to a hard cap of **240 s**;
- when the budget reaches 0, synthesis pauses until more credit arrives.

**Playing client** (streaming to speakers): send `credit` with the real playback duration
after each buffer/source finishes. This keeps the server at most `lead_seconds` ahead of the
listener — useful for live playback, and what the built-in player does.

**Downloading client** (saving to a file): you consume audio as fast as it arrives, so
credit each binary frame immediately with `bytes / 2 / sample_rate` seconds. The transfer
then runs at synthesis speed without ever stalling.

`{"type":"underrun"}` additionally switches flow matching from 10 to 6 steps to catch up
faster; after **30 s** of stable credited playback the server returns to 10 steps. A fixed
`flow_steps` request parameter disables this adaptation. `pause`/`resume` stop synthesis
regardless of credit.

---

## 8. `POST /longform/stream`

Same form fields; response is a single HTTP stream — no WebSocket needed:

```bash
curl -X POST http://127.0.0.1:50000/longform/stream \
  -F tts_text="Длинный текст…" -F mode=zero_shot -F spk_id=test2 \
  -o speech.pcm
```

- Content type `audio/L16`; headers: `X-Sample-Rate` (e.g. `24000`), `X-Audio-Channels: 1`,
  `X-Audio-Format: s16le`, `Cache-Control: no-store`.
- The body is the same PCM16 LE mono stream, synthesized lazily while the client reads.
- The server credits itself for every chunk sent — a plain reader gets the full audio at
  synthesis speed. There is no pause control; **closing the connection cancels** the rest of
  the generation. Use this endpoint for batch jobs; use the WebSocket for playback.

---

## 9. `POST /longform/default-voice`

Configures the server-wide default saved voice used by the web player and by API requests
with an empty `spk_id` (see [Choosing a voice](#2-choosing-a-voice)).

```bash
# set
curl -X POST http://127.0.0.1:50000/longform/default-voice -F spk_id=test2
# {"default_voice": "test2"}

# clear (empty spk_id)
curl -X POST http://127.0.0.1:50000/longform/default-voice -F spk_id=
# {"default_voice": ""}
```

The choice survives a server restart (stored as `longform_default_voice.json` in the model
directory). Setting a voice that does not exist or is not a saved voice fails with 400.
Deleting a voice elsewhere automatically voids the default.

---

## 10. Audio format

| Property | Value |
|---|---|
| Encoding | signed 16-bit little-endian PCM (`s16le`) |
| Channels | 1 (mono) |
| Sample rate | in `X-Sample-Rate` header and `started` event; **24 000 Hz** for Fun-CosyVoice3-0.5B |
| Container | none — raw frames; 2 bytes per sample; seconds = `bytes / 2 / sample_rate` |

To wrap a downloaded stream in a WAV file, prepend a 44-byte canonical PCM header (see the
examples — every one contains a helper). Reference conversion with ffmpeg (ffmpeg is **not**
installed in this Windows setup; the command is for reference):

```bash
ffmpeg -f s16le -ar 24000 -ac 1 -i speech.pcm speech.wav
```

---

## 11. Errors

**HTTP 400** from `/longform/sessions`, `/longform/stream`, `/longform/default-voice` —
`{"detail": "<message>"}`. Messages come from validation and include, among others:

| Message | Cause |
|---|---|
| `Enter text to synthesize.` | empty `tts_text` |
| `Unsupported synthesis mode.` | unknown `mode` |
| `Select an available pretrained voice.` | `spk_id` is not a pretrained voice (`sft`/`instruct`) |
| `The selected saved voice is not available.` | `spk_id` (or the default voice) is not a saved voice |
| `Upload a reference audio clip or select a saved voice.` | `zero_shot` without voice and clip |
| `Upload a reference audio clip or select a saved voice for cross-language synthesis.` | same for `cross_lingual` |
| `Enter the transcript of the reference audio.` | `zero_shot` clip without `prompt_text` |
| `Enter a speech instruction.` | `instruct2`/`instruct` without `instruct_text` |
| `Upload a reference audio clip for natural-language control.` | `instruct2` without `prompt_wav` |
| `Natural-language control with a reference clip requires CosyVoice3.` | `instruct2` on an older model |
| `The reference audio file is empty.` | uploaded 0-byte file |
| `Could not read the reference audio.` | undecodable audio file |
| `The reference audio sample rate must be at least 16000 Hz.` | low sample rate |
| `The reference audio must be longer than zero and at most 30 seconds.` | clip out of length limits |
| `The reference audio file was not found.` | internal path check failed |
| `Could not prepare the synthesis text.` | text normalization failed |
| `The text contains nothing to pronounce.` | nothing left after normalization |
| `The default_voice flag must be "auto" or "off".` | bad `default_voice` value |
| `Could not save the default voice. Check write access to the model folder.` | disk error on `/longform/default-voice` |
| `LLM sampling overrides are not available for this model.` | sampling fields on vLLM/non-v3 |
| `Flow steps must be a whole number from 4 to 10.` / `Seed must be a whole number from 0 to 2147483647.` / `Segment size must be a whole number from 32 to 240.` / `Boundary overlap must be a number from 0 to 50.` / `Top-p must be a number from 0.05 to 1.` / `Top-k must be a whole number from 1 to 100.` / `Repeat window must be a whole number from 1 to 50.` / `Repeat threshold must be a number from 0 to 1.` | out-of-range or malformed numeric field |

**HTTP 422** — FastAPI form validation failed (e.g. `seed=abc` where an int is expected, or
a missing required field). The body lists the offending fields; treat it like 400.

**WebSocket close 4404 / 4409** — session not found / already claimed (see section 6).

**Mid-stream errors** — the `error` event (synthesis failure) or an abruptly closed socket.
For `POST /longform/stream` a synthesis failure surfaces as a dropped/shortened stream after
some audio may already have been received; for guaranteed detection of per-request problems
create the session first (`/longform/sessions`) and only then start streaming.

**Timeouts**: session creation can take a few seconds (voice-profile extraction for uploaded
clips is the slow part). The WebSocket carries no keep-alive requirement, but a silent
server between events is normal — synthesis of a segment can take tens of seconds.

---

## 12. Limits and behaviour

- **One synthesis at a time.** All requests share one GPU/model: concurrent sessions are
  serialized internally; a second request waits, it does not fail.
- **Real-time factor.** Synthesis speed depends on the GPU. If a segment takes longer to
  synthesize than its audio lasts, a playing client will eventually starve (buffer underrun)
  no matter how large the buffer is — reduce quality (`flow_steps`, `target_tokens`) or use
  the `/longform/stream` batch endpoint instead of live playback.
- **Cancellation is not instant.** `cancel` / disconnect stop *new* synthesis; the model call
  already in flight runs to completion before resources are freed. Its audio is discarded.
- **Temp voices are cleaned up.** Profiles made from uploaded clips (`spk_id: "longform-…"`)
  are removed when the session ends and are never persisted.
- **Default voice is resolved at session creation.** Changing it mid-session has no effect
  on already-created sessions.
- **Idle sessions expire** after 15 minutes if never claimed.
- **Text boundaries.** Russian number normalization keeps spaces after sentence punctuation
  and does not treat a dot inside `1.5`, `2.0.1`, `03.05.2026` or `example.com` as a sentence
  break. Phrase splitting understands `…`, closing quotes/brackets and line breaks. If one
  phrase still exceeds `target_tokens` (for example a long list without full stops), it is
  split at clause boundaries, then spaces, then characters, so no planned segment is larger
  than `target_tokens`.

---

## 13. Playback buffering guide

This is what the built-in player does; any playback client should do something similar:

1. Buffer ~2.5 s of audio before starting playback (5 s for a smoother-but-later start).
2. After each buffered chunk finishes playing, send `credit` with its duration.
3. If playback ever catches up with synthesis (buffer empty), send `underrun` and wait until
   ~2.5 s is buffered again; increase the target after repeated early underruns.
4. On `done`, keep playing until all buffered audio drains, then finish. On `error`,
   disconnect and report.

Downloading clients (section 7) need none of this: credit every frame as it arrives.

---

## 14. Complete client examples

All four do the same thing: pick a voice (default or first saved), create a `zero_shot`
session, stream audio over the WebSocket with credits, and save `longform-out.wav`.
They are extracted verbatim from this document and were executed against a live server.

### curl

```bash
BASE=http://127.0.0.1:50000

curl $BASE/longform/options

curl -X POST $BASE/longform/sessions \
  -F tts_text="Привет! Это проверка потокового синтеза длинного текста через API." \
  -F mode=zero_shot -F spk_id=test2
# -> {"session_id":"…","sample_rate":24000,…}; then feed the id to a WS client.

# One-shot download without WebSocket:
curl -X POST $BASE/longform/stream \
  -F tts_text="Привет! Это проверка." -F mode=zero_shot -F spk_id=test2 \
  -o speech.pcm
```

### Python

Requires `requests` and `websockets` ≥ 12 (`pip install requests websockets`).
The sync WebSocket client keeps the example linear.

```python
import json
import wave

import requests
from websockets.sync.client import connect

BASE = "http://127.0.0.1:50000"
WS_BASE = "ws://127.0.0.1:50000"

# 1. Options -> voice
options = requests.get(f"{BASE}/longform/options", timeout=10).json()
voice = options["default_voice"] or (options["saved_voices"] or [""])[0]

# 2. Create a session
form = {"tts_text": "Привет! Это проверка потокового синтеза длинного текста через API.",
        "mode": "zero_shot"}
if voice:
    form["spk_id"] = voice
r = requests.post(f"{BASE}/longform/sessions", data=form, timeout=120)
if not r.ok:
    raise RuntimeError(f"{r.status_code}: {r.json().get('detail')}")
session = r.json()
sample_rate = session["sample_rate"]
print("session", session["session_id"], "segments", session["segments"])

# 3. Stream with credits, 4. wrap into WAV
pcm = bytearray()
with connect(f"{WS_BASE}/ws/longform/{session['session_id']}", close_timeout=5) as ws:
    while True:
        message = ws.recv(timeout=120)          # str = JSON event, bytes = audio
        if isinstance(message, bytes):
            pcm += message
            seconds = len(message) / 2 / sample_rate
            ws.send(json.dumps({"type": "credit", "seconds": seconds}))
            continue
        event = json.loads(message)
        kind = event.get("type")
        if kind == "segment" and event.get("state") == "start":
            print("segment", event["index"], event["text"][:60])
        elif kind == "done":
            break
        elif kind == "error":
            raise RuntimeError(event.get("message"))

with wave.open("longform-out.wav", "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sample_rate)
    w.writeframes(bytes(pcm))
print(f"saved longform-out.wav, {len(pcm) / 2 / sample_rate:.1f} s")
```

### JavaScript / Node.js

Node 22+ (built-in `fetch`, `FormData`, `WebSocket` — no dependencies). Save as `*.mjs`.

```js
import fs from "node:fs";

const BASE = "http://127.0.0.1:50000";

// 1. Options -> voice
const options = await (await fetch(`${BASE}/longform/options`)).json();
const voice = options.default_voice || options.saved_voices[0] || "";

// 2. Create a session
const form = new FormData();
form.append("tts_text", "Привет! Это проверка потокового синтеза длинного текста через API.");
form.append("mode", "zero_shot");
if (voice) form.append("spk_id", voice);
const res = await fetch(`${BASE}/longform/sessions`, { method: "POST", body: form });
if (!res.ok) throw new Error(`${res.status}: ${(await res.json()).detail}`);
const session = await res.json();
const sampleRate = session.sample_rate;
console.log("session", session.session_id, "segments", session.segments);

// 3. Stream with credits
const ws = new WebSocket(`ws://127.0.0.1:50000/ws/longform/${session.session_id}`);
ws.binaryType = "arraybuffer";
const chunks = [];

ws.onerror = (e) => { throw new Error(`WebSocket error: ${e.message}`); };
ws.onmessage = (event) => {
  if (event.data instanceof ArrayBuffer) {
    chunks.push(Buffer.from(event.data));
    ws.send(JSON.stringify({ type: "credit", seconds: event.data.byteLength / 2 / sampleRate }));
    return;
  }
  const msg = JSON.parse(event.data);
  if (msg.type === "segment" && msg.state === "start") console.log("segment", msg.index, msg.text.slice(0, 60));
  else if (msg.type === "done") finish();
  else if (msg.type === "error") { console.error(msg.message); process.exitCode = 1; finish(); }
  // "started" and "cancelled" need no action here
};

function finish() {
  // 4. Wrap the collected PCM into a WAV file (44-byte canonical header)
  const pcm = Buffer.concat(chunks);
  const header = Buffer.alloc(44);
  header.write("RIFF", 0); header.writeUInt32LE(36 + pcm.length, 4); header.write("WAVE", 8);
  header.write("fmt ", 12); header.writeUInt32LE(16, 16); header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22); header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28); header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34); header.write("data", 36); header.writeUInt32LE(pcm.length, 40);
  fs.writeFileSync("longform-out.wav", Buffer.concat([header, pcm]));
  console.log(`saved longform-out.wav, ${(pcm.length / 2 / sampleRate).toFixed(1)} s`);
  ws.close();
}
```

### C# / .NET

.NET 8+ console project (no external packages):

```csharp
using System.Net.WebSockets;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;

public static class LongformExample
{
    private const string Base = "http://127.0.0.1:50000";

    public static async Task Main()
    {
        using var http = new HttpClient();

        // 1. Options -> voice
        var options = JsonNode.Parse(await http.GetStringAsync($"{Base}/longform/options"))!;
        var voice = (string?)options["default_voice"] ?? "";
        if (voice == "")
            voice = (string?)options["saved_voices"]?.AsArray().FirstOrDefault() ?? "";

        // 2. Create a session
        using var form = new MultipartFormDataContent();
        form.Add(new StringContent("Привет! Это проверка потокового синтеза длинного текста через API."), "tts_text");
        form.Add(new StringContent("zero_shot"), "mode");
        if (voice != "") form.Add(new StringContent(voice), "spk_id");
        var res = await http.PostAsync($"{Base}/longform/sessions", form);
        var body = await res.Content.ReadAsStringAsync();
        if (!res.IsSuccessStatusCode) throw new HttpRequestException($"{(int)res.StatusCode}: {body}");
        var session = JsonNode.Parse(body)!;
        int sampleRate = (int)session["sample_rate"]!;
        Console.WriteLine($"session {session["session_id"]}, segments {session["segments"]}");

        // 3. Stream with credits
        using var ws = new ClientWebSocket();
        await ws.ConnectAsync(new Uri($"ws://127.0.0.1:50000/ws/longform/{session["session_id"]}"), default);
        var pcm = new MemoryStream();
        var buffer = new byte[64 * 1024];
        while (true)
        {
            var (binary, text) = await ReceiveAsync(ws, buffer);
            if (binary != null)
            {
                pcm.Write(binary);
                var credit = JsonSerializer.Serialize(new { type = "credit",
                    seconds = (double)binary.Length / 2 / sampleRate });
                await ws.SendAsync(Encoding.UTF8.GetBytes(credit), WebSocketMessageType.Text,
                    endOfMessage: true, cancellationToken: default);
            }
            else
            {
                var evt = JsonNode.Parse(text!)!;
                var type = (string?)evt["type"];
                if (type == "segment" && (string?)evt["state"] == "start")
                    Console.WriteLine($"segment {evt["index"]} {((string?)evt["text"])?[..60]}");
                else if (type == "done") break;
                else if (type == "error") throw new InvalidOperationException((string?)evt["message"]);
            }
        }

        // 4. Wrap the PCM into a WAV file (44-byte canonical header)
        using (var file = new FileStream("longform-out.wav", FileMode.Create))
        using (var w = new BinaryWriter(file))
        {
            w.Write("RIFF"u8); w.Write(36 + (int)pcm.Length); w.Write("WAVE"u8);
            w.Write("fmt "u8); w.Write(16); w.Write((short)1); w.Write((short)1);
            w.Write(sampleRate); w.Write(sampleRate * 2); w.Write((short)2); w.Write((short)16);
            w.Write("data"u8); w.Write((int)pcm.Length); w.Write(pcm.ToArray());
        }
        Console.WriteLine($"saved longform-out.wav, {pcm.Length / 2.0 / sampleRate:F1} s");
    }

    private static async Task<(byte[]? Binary, string? Text)> ReceiveAsync(
        WebSocket ws, byte[] buffer)
    {
        using var ms = new MemoryStream();
        WebSocketReceiveResult part;
        do
        {
            part = await ws.ReceiveAsync(new ArraySegment<byte>(buffer), default);
            if (part.MessageType == WebSocketMessageType.Close)
                throw new WebSocketException($"closed by server: {part.CloseStatus}");
            ms.Write(buffer, 0, part.Count);
        } while (!part.EndOfMessage);
        var data = ms.ToArray();
        return part.MessageType == WebSocketMessageType.Binary
            ? (data, null) : (null, Encoding.UTF8.GetString(data));
    }
}
```

---

## 15. Integration checklist

- [ ] Discover capabilities once via `GET /longform/options`; don't hardcode voice names.
- [ ] Create a session (`/longform/sessions`), read `sample_rate` and the applied `spk_id`.
- [ ] WebSocket: dispatch frames by type — binary ⇒ append to audio; text ⇒ JSON event.
- [ ] Concatenate binary frames in arrival order; frame sizes are arbitrary.
- [ ] Send `credit` (playback clients: after each chunk finishes; download clients: per frame).
- [ ] Stop on `done` (after draining buffered audio) or on `error`; handle close 4404/4409.
- [ ] Send `cancel` and close the socket when the user stops early.
- [ ] On 400, surface `detail` — messages are user-actionable (see section 11).
- [ ] Don't expose the server publicly — it has no authentication.
