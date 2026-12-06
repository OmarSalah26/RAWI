---
title: Rawi
emoji: 🎙️
colorFrom: green
colorTo: blue
sdk: static
pinned: true
---

<!--
Organization card for the Rawi Hugging Face organization (proposed name: rawi-ai).
To publish: create the organization, then create a repo named "README" of type Space with the
static SDK under it and upload this file as README.md. Keep it in sync with hub/build.py output.
-->

# Rawi · راوي

**Run Arabic speech models on your own machine.** Rawi is an Ollama-style local runtime for Arabic
text-to-speech and speech-to-text, with an OpenAI-compatible API, so apps like Open WebUI and the
OpenAI SDKs work unchanged. No audio leaves your computer.

```bash
uv tool install "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
rawi serve        # OpenAI base URL: http://127.0.0.1:11435/v1
```

## Curated models

Rawi does not re-host weights today: `rawi pull` downloads each model from its original
repository at a pinned commit.

| Rawi name | Task | Source | License | Notes |
| --- | --- | --- | --- | --- |
| `tiny-voca-ar` | Text to speech | [oddadmix/tiny-voca-arabic](https://huggingface.co/oddadmix/tiny-voca-arabic) | Apache-2.0 | 115 MB, MSA, fast on CPU, with the CATT diacritizer |
| `tiny-voca-ar-en` | Text to speech | [oddadmix/tiny-voca-arabic-code-switching](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching) | Apache-2.0 | MSA with English words mixed in, two voices |
| `whisper-turbo` | Speech to text | [deepdml/faster-whisper-large-v3-turbo-ct2](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) | MIT | default STT, ungated |
| `whisper-small` | Speech to text | [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small) | MIT | for low-RAM machines |
| `cohere-ar` | Speech to text | [CohereLabs/cohere-transcribe-arabic-07-2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026) | Apache-2.0 | best Arabic and dialect accuracy; gated, needs `rawi[cohere]` |

Browse them with sizes, dialects and install commands on the
[model hub](https://omarsalah26.github.io/RAWI-docs/hub/).

## What this organization is for

- Converted or quantized versions of Arabic speech models when the originals don't run well
  locally (for example ONNX or CTranslate2 exports), each with its source, license and
  conversion script.
- Benchmarks of Arabic speech models on consumer hardware.

## Contributing

Want a model in Rawi? Follow
[docs/MODELS.md](https://github.com/OmarSalah26/RAWI/blob/main/docs/MODELS.md): add a manifest
entry, reuse or write an engine, add tests, open a pull request.

<div dir="rtl">

## راوي

شغّل نماذج الكلام العربية على جهازك. راوي بيئة تشغيل محلية لتحويل النص إلى كلام والكلام إلى نص
بالعربية، مع واجهة متوافقة مع OpenAI، فتعمل معه تطبيقات مثل Open WebUI دون تعديل. لا يغادر أي صوت
حاسوبك.

</div>

*Audio produced by text-to-speech models is synthetic. Please tell your listeners.*
