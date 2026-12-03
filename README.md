# Rawi (راوي)

Run Arabic speech models locally. `rawi pull` a model, `rawi run` it from the terminal, or
`rawi serve` an OpenAI-compatible API that apps like Open WebUI and the OpenAI SDKs can call.
Fully local: no audio leaves your machine.

> **Status:** v0.0.1, pre-release. All v1 milestones through M6 are done; see
> [docs/PHASES.md](docs/PHASES.md).

## Quick start

```bash
uv tool install "rawi @ git+https://github.com/OmarSalah26/RAWI"   # macOS/Linux; or pipx
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav             # offers to pull it first
rawi serve                                                          # http://127.0.0.1:11435/v1
```

Transcribe with `rawi run whisper-turbo hello.wav`, list models with `rawi models available`, and
see loaded ones with `rawi ps`. Docker, macOS details and the optional Cohere engine are in
[docs/INSTALL.md](docs/INSTALL.md).

A few of the built-in models (`rawi models available` lists them all):

| Model | Task | Notes |
| --- | --- | --- |
| `tiny-voca-ar` | Text to speech | 115 MB, MSA, fast on CPU (default TTS) |
| `whisper-turbo` | Speech to text | default STT, ungated |
| `whisper-small` | Speech to text | for low-RAM machines |
| `cohere-ar` | Speech to text | best Arabic and dialect accuracy; gated, needs `rawi[cohere]` |

Browse them on the [model hub](https://omarsalah26.github.io/RAWI/), or add one with
[docs/MODELS.md](docs/MODELS.md).

## Use it from apps

Any OpenAI SDK works by changing the base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")
client.audio.speech.create(model="tiny-voca-ar", voice="alloy", input="مرحبا").write_to_file("out.wav")
print(client.audio.transcriptions.create(model="whisper-1", file=open("out.wav", "rb")).text)
```

**Open WebUI:** in Admin Settings > Audio, set both the Speech-to-Text and Text-to-Speech engines
to *OpenAI* with API base URL `http://localhost:11435/v1` (from Docker:
`http://host.docker.internal:11435/v1`) and any API key; use model `whisper-turbo` for STT, and
model `tiny-voca-ar` with voice `default` for TTS. Or run both together with
`docker compose -f docker/docker-compose.yml --profile webui up -d`.

Models load on first use and unload after `RAWI_KEEP_ALIVE` (default `5m`). The full API, including
streaming, errors and the `/api` management routes, is in [docs/API.md](docs/API.md).

## Development

```bash
uv sync --extra dev
uv run rawi --help
uv run pytest -m "not slow"
uv run ruff check . && uv run ruff format --check .
uv run mypy src/rawi
```

## Synthetic voice disclosure

Audio produced by Rawi's text-to-speech models is synthetic. Please tell listeners when audio
they hear was generated. API responses carry the header `X-Rawi-Synthetic: true`.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for model and code attributions.

---

<div dir="rtl">

## راوي

شغّل نماذج الكلام العربية على جهازك. نزّل نموذجًا بالأمر `rawi pull`، وشغّله من الطرفية بالأمر
`rawi run`، أو شغّل خادمًا متوافقًا مع واجهة OpenAI بالأمر `rawi serve` لتستخدمه تطبيقات مثل
Open WebUI. كل شيء يعمل محليًا ولا يغادر أي صوت جهازك.

> **الحالة:** إصدار تجريبي مبكر. خارطة الطريق في [docs/PHASES.md](docs/PHASES.md).

```bash
uv tool install "rawi @ git+https://github.com/OmarSalah26/RAWI"
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
rawi serve
```

### تنبيه الصوت الاصطناعي

الصوت الناتج عن نماذج تحويل النص إلى كلام في راوي صوت اصطناعي. يُرجى إخبار المستمعين بذلك.

</div>
