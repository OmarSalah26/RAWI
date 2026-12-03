# Rawi (راوي)

Run Arabic speech models locally. `rawi pull` a model, `rawi run` it from the terminal, or
`rawi serve` an OpenAI-compatible API that apps like Open WebUI and the OpenAI SDKs can call.
Fully local: no audio leaves your machine.

> **Status:** early development (milestone M0, scaffold). See
> [docs/PHASES.md](docs/PHASES.md) for the roadmap.

## Quick start

_Coming in M2–M4._

```bash
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
rawi serve
```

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
