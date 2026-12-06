# OpenAI SDKs and other clients

Anything that can call OpenAI's audio API can call Rawi. Set the **base URL** to
`http://127.0.0.1:11435/v1` and pass any API key (or your `RAWI_API_KEY` if you set one).

## Model names

Use Rawi model names (`tiny-voca-ar`, `whisper-turbo`, …), or keep OpenAI's names and let Rawi
map them to the defaults:

| OpenAI name | Maps to |
| --- | --- |
| `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` | `RAWI_DEFAULT_TTS` (default `tiny-voca-ar`) |
| `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` | `RAWI_DEFAULT_STT` (default `whisper-turbo`) |

The model must be downloaded first (`rawi pull`, or `POST /api/pull`).

## Python

```bash
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")

# Text to speech
client.audio.speech.create(
    model="tiny-voca-ar-v2",
    voice="nf2",
    input="أعلنت الأرصاد الجوية عن أمطار غزيرة غدًا.",
    response_format="wav",
    speed=1.0,
).write_to_file("weather.wav")

# Speech to text
with open("weather.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-turbo", file=f).text)

# Rawi extras go in extra_body
client.audio.speech.create(
    model="tiny-voca-ar", voice="a000", input="صوت أعمق",
    extra_body={"pitch_shift": -2, "keep_alive": "30m"},
).write_to_file("deep.wav")
```

Without the SDK, using `httpx` or `requests`:

```python
import httpx

r = httpx.post(
    "http://127.0.0.1:11435/v1/audio/speech",
    json={"model": "tiny-voca-ar", "input": "مرحبا"},
    timeout=120,
)
r.raise_for_status()
open("hello.wav", "wb").write(r.content)
print(r.headers["X-Rawi-Synthetic"])   # "true"
```

## JavaScript / TypeScript

```bash
npm install openai
```

```ts
import fs from "node:fs";
import OpenAI from "openai";

const client = new OpenAI({ baseURL: "http://127.0.0.1:11435/v1", apiKey: "unused" });

const speech = await client.audio.speech.create({
  model: "supertonic-3",
  voice: "F2",
  input: "أهلًا بك في راوي",
});
fs.writeFileSync("hello.wav", Buffer.from(await speech.arrayBuffer()));

const transcript = await client.audio.transcriptions.create({
  model: "whisper-1",
  file: fs.createReadStream("hello.wav"),
  language: "ar",
});
console.log(transcript.text);
```

In the browser, use `fetch` with a `FormData` body for uploads. The server does not send CORS
headers, so call it from your backend or put it behind a proxy that adds them.

## curl

```bash
# TTS as MP3 (needs ffmpeg on the server)
curl http://127.0.0.1:11435/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "tts-1", "input": "مرحبا بالعالم", "response_format": "mp3"}' \
  -o hello.mp3

# STT as plain text
curl http://127.0.0.1:11435/v1/audio/transcriptions \
  -F file=@hello.mp3 -F model=whisper-1 -F response_format=text

# With an API key
curl http://127.0.0.1:11435/v1/models -H "Authorization: Bearer $RAWI_API_KEY"
```

## Other apps

Any app with an "OpenAI-compatible" speech setting works the same way: base URL
`http://<host>:11435/v1`, any key, and a Rawi model name. See [Open WebUI](open-webui.md) for a
step-by-step example, and [LiveKit voice agent](livekit.md) for a real-time voice agent.

## Differences from OpenAI

- The default `response_format` for speech is `wav`, not `mp3`.
- OpenAI voice names fall back to the model's default voice (with an `X-Rawi-Warnings` header).
- `instructions` and other newer OpenAI speech fields are accepted and ignored.
- `/v1/audio/translations` is not supported (501).
- Rawi adds `pitch_shift`, `pitch_range` and `keep_alive` to speech requests, and `keep_alive` to
  transcription requests.
