# Rawi (راوي)

**Run Arabic speech models on your own machine.** Rawi is an Ollama-style runtime for Arabic
text-to-speech (TTS) and speech-to-text (STT): `rawi pull` a model, `rawi run` it from the
terminal, or `rawi serve` an OpenAI-compatible API that Open WebUI, the OpenAI SDKs and any other
OpenAI client can call by changing one URL.

Everything runs locally. No text or audio leaves your computer, and there is no account to create.

[English](#quick-start) · [العربية](#راوي-بالعربية) · [Documentation](https://omarsalah26.github.io/RAWI/docs/) · [Model hub](https://omarsalah26.github.io/RAWI/docs/hub/)

> **Status:** v0.0.1, pre-release. Not on PyPI yet, so you install it from GitHub. The CLI and
> the OpenAI-compatible API are working; options may still grow.

## Features

- **Arabic first:** voices for Modern Standard Arabic and Saudi Arabic, and transcription that
  handles Egyptian, Gulf, Levantine, Maghrebi, Iraqi and other dialects. Text is normalized,
  numbers are spelled out, and missing tashkeel is added automatically.
- **OpenAI-compatible:** `/v1/audio/speech` and `/v1/audio/transcriptions`, including the `tts-1`
  and `whisper-1` aliases, streaming, and OpenAI's error format.
- **Ollama-style:** `pull`, `run`, `list`, `ps`, `serve`. Models load on first use and unload
  after an idle timeout (`keep_alive`).
- **Light base install:** every TTS model and every Whisper model runs on the CPU with ONNX
  Runtime or CTranslate2, no PyTorch. Heavier, more accurate STT models are optional extras.
- **macOS, Linux and Docker:** native on Apple Silicon and Intel Macs, plus multi-arch images and
  a ready-made Open WebUI setup.
- **Reproducible:** every built-in model is pinned to an exact Hugging Face commit.

## Install

```bash
# macOS (Linux: install ffmpeg with your package manager)
brew install uv ffmpeg
uv tool install "rawi @ git+https://github.com/OmarSalah26/RAWI"
rawi version
```

Or with pipx: `pipx install "git+https://github.com/OmarSalah26/RAWI"`. ffmpeg is optional; it
adds mp3/opus/aac output and decoding of mp3, m4a and webm uploads.

Optional extras for the heavier models (each pulls in PyTorch; install only the ones you use):

| Extra | Unlocks | Install |
| --- | --- | --- |
| `qwen` | `qwen3-asr`, `qwen3-asr-0.6b` | `uv tool install --force "rawi[qwen] @ git+https://github.com/OmarSalah26/RAWI"` |
| `cohere` | `cohere-ar`, `cohere-transcribe`, `sygma-ar` (gated: accept the terms and set `HF_TOKEN`) | `uv tool install --force "rawi[cohere] @ git+https://github.com/OmarSalah26/RAWI"` |
| `audar` | `audar-turbo`, `audar-flash` (custom AudarAI license; can't share an install with `qwen`/`cohere`) | `uv tool install --force "rawi[audar] @ git+https://github.com/OmarSalah26/RAWI"` |
| `ctc` | `w2v-bert-ar`, `wav2vec2-xlsr-ar`; non-commercial: `mms-1b-all` | `uv tool install --force "rawi[ctc] @ git+https://github.com/OmarSalah26/RAWI"` |
| `speechbrain` | `hubert-ar`, `speechbrain-ar` | `uv tool install --force "rawi[speechbrain] @ git+https://github.com/OmarSalah26/RAWI"` |
| `chatterbox` | `chatterbox-ar`, `lahgtna`, `lahgtna-v0` (can't share an install with the others) | `uv tool install --force "rawi[chatterbox] @ git+https://github.com/OmarSalah26/RAWI"` |
| `voxcpm` | `voxcpm2` | `uv tool install --force "rawi[voxcpm] @ git+https://github.com/OmarSalah26/RAWI"` |
| `f5` | `silma-tts`, `habibi-msa`, `habibi-egy`, `habibi-irq`, `habibi-mar`, `habibi-alg`; non-commercial: `habibi`, `habibi-sau`, `habibi-uae`, `arabic-f5` | `uv tool install --force "rawi[f5] @ git+https://github.com/OmarSalah26/RAWI"` |
| `kokoro` | `nabra` (uses espeak-ng, GPL-3.0) | `uv tool install --force "rawi[kokoro] @ git+https://github.com/OmarSalah26/RAWI"` |
| `xtts` | `xtts-v2`, `fasih` (non-commercial) | `uv tool install --force "rawi[xtts] @ git+https://github.com/OmarSalah26/RAWI"` |
| `speecht5` | `speecht5-ar` (non-commercial) | `uv tool install --force "rawi[speecht5] @ git+https://github.com/OmarSalah26/RAWI"` |
| `omnivoice` | `omnivoice` (non-commercial) | `uv tool install --force "rawi[omnivoice] @ git+https://github.com/OmarSalah26/RAWI"` |
| `mlx` | `voxtral-tts`, `higgs-tts-3`, `fish-s2-pro`, `moss-tts-nano` (Mac with Apple Silicon only) | `uv tool install --force "rawi[mlx] @ git+https://github.com/OmarSalah26/RAWI"` |
| `all` | `qwen` + `cohere` | `uv tool install --force "rawi[all] @ git+https://github.com/OmarSalah26/RAWI"` |

More in [docs/INSTALL.md](docs/INSTALL.md).

## Quick start

```bash
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav --play   # speak (--play on macOS)
rawi run tiny-voca-ar -f story.txt -o story.wav                  # long text from a file

rawi pull whisper-turbo
rawi run whisper-turbo hello.wav                                 # transcribe
rawi run whisper-turbo call.mp3 --format json --language auto    # segments, detected language

rawi serve                                                       # http://127.0.0.1:11435/v1
```

Other commands: `rawi models available` (every model), `rawi list` (downloaded), `rawi show <model>`
(voices, license, size), `rawi ps` (loaded in the server), `rawi rm <model>`. If you skip
`rawi pull`, `rawi run` offers to download the model (`-y` says yes).

## Models

| Model | Task | Size | Notes |
| --- | --- | --- | --- |
| `tiny-voca-ar` ★ | TTS | 115 MB | Small, fast MSA voice on the CPU (24 kHz) |
| `tiny-voca-ar-v2` | TTS | 110 MB | Eight MSA voices in four styles: assistant, news, story, promo |
| `tiny-voca-saudi` | TTS | 110 MB | Saudi (Gulf) male voice, reads without MSA case endings |
| `tiny-voca-ar-en` | TTS | 115 MB | MSA with English words mixed in (`اجتماع الـ team على Zoom`), male + female voices |
| `supertonic-3` | TTS | 400 MB | Ten preset voices (`M1`-`M5`, `F1`-`F5`), 44.1 kHz; OpenRAIL-M |
| `tiny-voca-ar-en` | TTS | 115 MB | Arabic with English words mixed in; male and female voices |
| `nabra` | TTS | 415 MB | Small female MSA voice (Kokoro); needs `rawi[kokoro]` |
| `silma-tts` | TTS | 2.8 GB | Light MSA model with automatic tashkeel; needs `rawi[f5]` |
| `habibi-msa`, `-egy`, `-irq`, `-mar`, `-alg` | TTS | 1.4 GB each | One variety each: MSA, Egyptian, Iraqi, Moroccan, Algerian; needs `rawi[f5]` |
| `chatterbox-ar` | TTS | 3.2 GB | Natural, expressive MSA; needs `rawi[chatterbox]` |
| `lahgtna`, `lahgtna-v0` | TTS | 3.2 GB | Many Arabic dialects in one model; needs `rawi[chatterbox]` |
| `voxcpm2` | TTS | 5.0 GB | 48 kHz, voice designed from a description; needs `rawi[voxcpm]` |
| `chatterbox-ar` | TTS | 3.2 GB | Chatterbox Multilingual V3, 23 languages; needs `rawi[chatterbox]` |
| `lahgtna` | TTS | 3.2 GB | Arabic dialects (Egypt, Gulf, Maghreb, Iraq, Levant, Sudan); `rawi[chatterbox]` |
| `lahgtna-v0` | TTS | 3.2 GB | First Lahgtna release, for comparison; `rawi[chatterbox]` |
| `voxcpm2` | TTS | 5 GB | 2B, 48 kHz, voices designed from a description (GPU recommended); `rawi[voxcpm]` |
| `silma-tts` | TTS | 2.8 GB | SILMA TTS v1 Small, Arabic + English, auto tashkeel; `rawi[f5]` |
| `habibi-msa`, `-egy`, `-irq`, `-mar`, `-alg` | TTS | 1.4 GB each | Habibi dialect models (MSA, Egyptian, Iraqi, Moroccan, Algerian); `rawi[f5]` |
| `nabra` | TTS | 415 MB | Nabra-82M, female MSA voice, fast on CPU; `rawi[kokoro]` |
| `habibi` | TTS | 1.4 GB | Habibi Unified: MSA and six dialects, the voice picks the dialect; `rawi[f5]`, non-commercial |
| `habibi-sau`, `habibi-uae` | TTS | 1.4 GB each | Habibi Saudi (Najdi, Hijazi, Gulf voices) and Emirati; `rawi[f5]`, non-commercial |
| `arabic-f5` | TTS | 5.5 GB | Arabic F5-TTS v2, MSA with auto tashkeel; `rawi[f5]`, non-commercial research |
| `fasih` | TTS | 2 GB | Fasih: professional male MSA voice (XTTS v2 fine-tune); `rawi[xtts]`, non-commercial |
| `xtts-v2` | TTS | 1.9 GB | Coqui XTTS v2, multilingual with built-in speakers; `rawi[xtts]`, non-commercial |
| `speecht5-ar` | TTS | 610 MB | SpeechT5 ClArTTS, Classical Arabic male voice, 16 kHz; `rawi[speecht5]`, non-commercial |
| `omnivoice` | TTS | 3.3 GB | OmniVoice, 600+ languages, voice from a description; `rawi[omnivoice]`, non-commercial |
| `voxtral-tts`, `higgs-tts-3`, `fish-s2-pro`, `moss-tts-nano` | TTS | 0.3-11 GB | Mac with Apple Silicon only, through mlx-audio; `rawi[mlx]`, mostly non-commercial |
| `whisper-turbo` ★ | STT | 1.6 GB | Fast and accurate, ungated |
| `whisper-small` | STT | 490 MB | For low-memory machines |
| `whisper-medium` | STT | 1.5 GB | Between small and turbo |
| `whisper-large-v3` | STT | 3.1 GB | A bit more accurate than turbo on Arabic, slower |
| `whisper-dialectal` | STT | 3.1 GB | Fine-tuned on 13 Arabic dialects |
| `qwen3-asr` | STT | 4.1 GB | More accurate than Whisper on Arabic; needs `rawi[qwen]` |
| `cohere-ar` | STT | 4.1 GB | Best Arabic and dialect accuracy; gated, needs `rawi[cohere]` |
| `sygma-ar` | STT | 4.1 GB | cohere-ar with Sygma's 8-best decoding: more accurate, slower; gated, `rawi[cohere]` |
| `audar-turbo` | STT | 4.7 GB | Audar ASR Turbo, top-tier dialect accuracy; `rawi[audar]`, custom license |
| `audar-flash` | STT | 1.6 GB | Audar ASR Flash, small and fast; `rawi[audar]`, custom license |
| `cohere-transcribe` | STT | 4.1 GB | Cohere Transcribe multilingual (14 languages); gated, `rawi[cohere]` |
| `qwen3-asr-0.6b` | STT | 1.6 GB | Smaller, faster Qwen3-ASR; `rawi[qwen]` |
| `whisper-large-v2`, `whisper-large-v1` | STT | 3.1 GB each | Older Whisper large versions |
| `hubert-ar`, `speechbrain-ar` | STT | 1.3 GB each | Arabic CTC models (SpeechBrain); `rawi[speechbrain]` |
| `w2v-bert-ar`, `wav2vec2-xlsr-ar` | STT | 1.3-2.4 GB | Arabic CTC models; `rawi[ctc]` |
| `mms-1b-all` | STT | 3.9 GB | Meta MMS with the Arabic adapter; `rawi[ctc]`, non-commercial |

★ default for its task. Licenses and sources are in [NOTICE](NOTICE); browse the models on the
[model hub](https://omarsalah26.github.io/RAWI/docs/hub/) or add your own with
[docs/MODELS.md](docs/MODELS.md).

## Use it from apps

Point any OpenAI SDK at Rawi:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")

client.audio.speech.create(
    model="tiny-voca-ar-v2", voice="nf2", input="إليكم موجز الأنباء"
).write_to_file("news.wav")

with open("news.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-turbo", file=f).text)
```

Or curl:

```bash
curl http://127.0.0.1:11435/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model": "tiny-voca-ar", "input": "السلام عليكم"}' -o salam.wav
curl http://127.0.0.1:11435/v1/audio/transcriptions -F file=@salam.wav -F model=whisper-turbo
```

OpenAI's model names work too: `tts-1` maps to `RAWI_DEFAULT_TTS` and `whisper-1` to
`RAWI_DEFAULT_STT`. Models stay loaded for `RAWI_KEEP_ALIVE` (default `5m`). Set `RAWI_API_KEY`
to require a bearer token. The full API, with streaming, errors and the `/api` management
routes, is in [docs/API.md](docs/API.md).

**Open WebUI:** in Admin Panel > Settings > Audio, set both the Speech-to-Text and Text-to-Speech
engines to *OpenAI*, with API base URL `http://localhost:11435/v1` (from Docker:
`http://host.docker.internal:11435/v1`) and any API key. Use model `whisper-turbo` for STT, and
model `tiny-voca-ar` with voice `default` for TTS.

## Docker

```bash
docker build -f docker/Dockerfile -t rawi .
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data rawi
docker exec rawi rawi pull tiny-voca-ar

# Or Rawi plus Open WebUI (http://localhost:3000), already wired for voice:
docker compose -f docker/docker-compose.yml --profile webui up -d
```

Images `ghcr.io/omarsalah26/rawi:latest` and `:cohere` are published for `linux/amd64` and
`linux/arm64` when a release is tagged. Details in [docs/INSTALL.md](docs/INSTALL.md#docker).

## Documentation

| | |
| --- | --- |
| [Documentation website](https://omarsalah26.github.io/RAWI/docs/) | Full guides and reference (source in `website/`) |
| [docs/INSTALL.md](docs/INSTALL.md) | macOS, Linux, Docker, extras |
| [docs/API.md](docs/API.md) | HTTP API: every route, field and error code |
| [docs/MODELS.md](docs/MODELS.md) | Adding a model |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How Rawi is built |
| [CHANGELOG.md](CHANGELOG.md) | What changed |

## Development

```bash
uv sync --extra dev               # add --extra cohere / qwen / voxcpm / f5 / kokoro / chatterbox / xtts / speecht5 / omnivoice / mlx
uv run rawi --help
uv run pytest -m "not slow"       # fast tests; -m slow downloads real models
uv run ruff check . && uv run ruff format --check .
uv run mypy src/rawi
```

## Synthetic voice disclosure

Audio produced by Rawi's text-to-speech models is synthetic. Please tell listeners when audio
they hear was generated, and don't use it to impersonate anyone. API responses carry the header
`X-Rawi-Synthetic: true`.

## License

Apache-2.0. See [LICENSE](LICENSE). Model weights are downloaded from their publishers and keep
their own licenses; see [NOTICE](NOTICE) for model and code attributions.

---

<div dir="rtl">

## راوي بالعربية

**شغّل نماذج الكلام العربية على جهازك.** راوي أداة لتحويل النص العربي إلى كلام وتحويل الكلام إلى
نص، تعمل على طريقة Ollama: نزّل نموذجًا بالأمر `rawi pull`، وشغّله من الطرفية بالأمر `rawi run`،
أو شغّل خادمًا متوافقًا مع واجهة OpenAI بالأمر `rawi serve` لتستخدمه تطبيقات مثل Open WebUI.
كل شيء يعمل محليًا ولا يغادر أي نص أو صوت جهازك.

> **الحالة:** إصدار تجريبي مبكر (0.0.1)، غير منشور على PyPI بعد، لذا يُثبَّت من GitHub.

### التثبيت والبدء السريع

```bash
brew install uv ffmpeg
uv tool install "rawi @ git+https://github.com/OmarSalah26/RAWI"

rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي" -o hello.wav
rawi run whisper-turbo hello.wav
rawi serve
```

### النماذج

| النموذج | المهمة | الحجم | ملاحظات |
| --- | --- | --- | --- |
| `tiny-voca-ar` ★ | نص إلى كلام | 115 MB | فصحى، صغير وسريع |
| `tiny-voca-ar-v2` | نص إلى كلام | 110 MB | ثمانية أصوات فصحى: مساعد، أخبار، قصص، إعلانات |
| `tiny-voca-saudi` | نص إلى كلام | 110 MB | صوت سعودي |
| `tiny-voca-ar-en` | نص إلى كلام | 115 MB | فصحى مع كلمات إنجليزية، صوتا رجل وامرأة |
| `supertonic-3` | نص إلى كلام | 400 MB | عشرة أصوات جاهزة بجودة 44.1 kHz |
| `chatterbox-ar` | نص إلى كلام | 3.2 GB | Chatterbox متعدد اللغات (V3)، يتطلب `rawi[chatterbox]` |
| `lahgtna` | نص إلى كلام | 3.2 GB | لهجتنا: لهجات عربية (مصرية، خليجية، مغاربية، عراقية، شامية، سودانية) |
| `lahgtna-v0` | نص إلى كلام | 3.2 GB | الإصدار الأول من لهجتنا |
| `voxcpm2` | نص إلى كلام | 5 GB | 48 kHz، يصمم الصوت من وصف نصي، يتطلب `rawi[voxcpm]` |
| `silma-tts` | نص إلى كلام | 2.8 GB | سلمى: عربي وإنجليزي مع تشكيل تلقائي، يتطلب `rawi[f5]` |
| `habibi-msa`، `-egy`، `-irq`، `-mar`، `-alg` | نص إلى كلام | 1.4 GB | حبيبي: فصحى، مصرية، عراقية، مغربية، جزائرية، يتطلب `rawi[f5]` |
| `nabra` | نص إلى كلام | 415 MB | نبرة: صوت نسائي فصيح وسريع، يتطلب `rawi[kokoro]` |
| `habibi`، `habibi-sau`، `habibi-uae` | نص إلى كلام | 1.4 GB | حبيبي: الموحد (كل اللهجات) والسعودي والإماراتي، يتطلب `rawi[f5]`، غير تجاري |
| `arabic-f5` | نص إلى كلام | 5.5 GB | Arabic F5-TTS v2 فصحى مع تشكيل تلقائي، يتطلب `rawi[f5]`، غير تجاري |
| `fasih`، `xtts-v2` | نص إلى كلام | 2 GB | فصيح (صوت رجالي فصيح) و XTTS v2، يتطلب `rawi[xtts]`، غير تجاري |
| `speecht5-ar` | نص إلى كلام | 610 MB | SpeechT5 للعربية الكلاسيكية، يتطلب `rawi[speecht5]`، غير تجاري |
| `omnivoice` | نص إلى كلام | 3.3 GB | OmniVoice يصمم الصوت من وصف، يتطلب `rawi[omnivoice]`، غير تجاري |
| `voxtral-tts`، `higgs-tts-3`، `fish-s2-pro`، `moss-tts-nano` | نص إلى كلام | 0.3-11 GB | لأجهزة Mac بشريحة Apple فقط، يتطلب `rawi[mlx]` |
| `whisper-turbo` ★ | كلام إلى نص | 1.6 GB | سريع ودقيق، لا يحتاج إلى حساب |
| `whisper-small` | كلام إلى نص | 490 MB | للأجهزة محدودة الذاكرة |
| `whisper-medium` | كلام إلى نص | 1.5 GB | حل وسط بين الدقة والسرعة |
| `whisper-large-v3` | كلام إلى نص | 3.1 GB | أدق قليلًا من Turbo لكنه أبطأ |
| `whisper-dialectal` | كلام إلى نص | 3.1 GB | مدرَّب على 13 لهجة عربية |
| `qwen3-asr` | كلام إلى نص | 4.1 GB | أدق من Whisper في العربية، يتطلب `rawi[qwen]` |
| `cohere-ar` | كلام إلى نص | 4.1 GB | الأدق في العربية ولهجاتها، يتطلب `rawi[cohere]` وقبول الشروط |
| `sygma-ar` | كلام إلى نص | 4.1 GB | نموذج Cohere العربي مع فك ترميز Sygma، أدق وأبطأ، يتطلب `rawi[cohere]` |
| `audar-turbo`، `audar-flash` | كلام إلى نص | 1.6-4.7 GB | Audar ASR للهجات العربية، يتطلب `rawi[audar]`، رخصة خاصة |
| `cohere-transcribe` | كلام إلى نص | 4.1 GB | Cohere متعدد اللغات، يتطلب `rawi[cohere]` |
| `qwen3-asr-0.6b` | كلام إلى نص | 1.6 GB | Qwen3-ASR الصغير، يتطلب `rawi[qwen]` |
| `whisper-large-v2`، `whisper-large-v1` | كلام إلى نص | 3.1 GB | إصدارات Whisper large الأقدم |
| `hubert-ar`، `speechbrain-ar`، `w2v-bert-ar`، `wav2vec2-xlsr-ar` | كلام إلى نص | 1.3-2.4 GB | نماذج CTC عربية، تتطلب `rawi[speechbrain]` أو `rawi[ctc]` |
| `mms-1b-all` | كلام إلى نص | 3.9 GB | MMS من Meta، يتطلب `rawi[ctc]`، غير تجاري |

★ النموذج الافتراضي لمهمته. الدليل الكامل في
[موقع التوثيق](https://omarsalah26.github.io/RAWI/docs/ar/).

### تنبيه الصوت الاصطناعي

الصوت الناتج عن نماذج تحويل النص إلى كلام في راوي صوت اصطناعي. يُرجى إخبار المستمعين بذلك، وعدم
استخدامه لانتحال شخصية أحد. تحمل كل استجابة من الخادم الترويسة `X-Rawi-Synthetic: true`.

</div>
