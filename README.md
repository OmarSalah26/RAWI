# Rawi (راوي)

Run Arabic speech models locally. `rawi pull` a model, `rawi run` it from the terminal, or
`rawi serve` an OpenAI-compatible API that apps like Open WebUI and the OpenAI SDKs can call.
Fully local: no audio leaves your machine.

> **Status:** early development (milestone M0, scaffold). See
> [docs/PHASES.md](docs/PHASES.md) for the roadmap.

## Quick start

```bash
rawi pull tiny-voca-ar
rawi pull whisper-turbo
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
rawi run whisper-turbo hello.wav
rawi serve            # http://127.0.0.1:11435/v1
```

Any OpenAI SDK works by changing the base URL:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")
client.audio.speech.create(model="tiny-voca-ar", voice="alloy", input="مرحبا").write_to_file("out.wav")
print(client.audio.transcriptions.create(model="whisper-1", file=open("out.wav", "rb")).text)
```

See [docs/INSTALL.md](docs/INSTALL.md) for macOS, Linux and Docker.

`rawi ps` shows loaded models. Models load on first use and unload after `RAWI_KEEP_ALIVE`
(default `5m`; per request with `keep_alive`).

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

> **الحالة:** في مرحلة التطوير المبكرة. خارطة الطريق في [docs/PHASES.md](docs/PHASES.md).

### تنبيه الصوت الاصطناعي

الصوت الناتج عن نماذج تحويل النص إلى كلام في راوي صوت اصطناعي. يُرجى إخبار المستمعين بذلك.

</div>
