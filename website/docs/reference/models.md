# Model catalog

Every model Rawi knows about, as listed by `rawi models available`. Each entry is pinned to an
exact Hugging Face commit, so `rawi pull` always downloads the same weights.

!!! tip
    `rawi show <model>` prints these details on your machine, including whether the model is
    downloaded. The source of truth is
    [`src/rawi/registry/models.yaml`](https://github.com/OmarSalah26/RAWI/blob/main/src/rawi/registry/models.yaml).

## Summary

| Model | Task | Size | License | Gated | Extra | Dialects |
| --- | --- | --- | --- | --- | --- | --- |
| [`tiny-voca-ar`](#tiny-voca-ar) ★ | TTS | 115 MB | Apache-2.0 | no | | MSA |
| [`tiny-voca-ar-v2`](#tiny-voca-ar-v2) | TTS | 110 MB | Apache-2.0 | no | | MSA |
| [`tiny-voca-saudi`](#tiny-voca-saudi) | TTS | 110 MB | Apache-2.0 | no | | Gulf (Saudi) |
| [`supertonic-3`](#supertonic-3) | TTS | 400 MB | OpenRAIL-M | no | | MSA |
| [`tiny-voca-ar-en`](#tiny-voca-ar-en) | TTS | 115 MB | Apache-2.0 | no | | MSA + English |
| [`nabra`](#nabra) | TTS | 415 MB | Apache-2.0 | no | `kokoro` | MSA |
| [`silma-tts`](#silma-tts) | TTS | 2.8 GB | Apache-2.0 | no | `f5` | MSA |
| [`habibi-msa`](#habibi) | TTS | 1.4 GB | Apache-2.0 | no | `f5` | MSA |
| [`habibi-egy`](#habibi) | TTS | 1.4 GB | Apache-2.0 | no | `f5` | Egyptian |
| [`habibi-irq`](#habibi) | TTS | 1.4 GB | Apache-2.0 | no | `f5` | Iraqi |
| [`habibi-mar`](#habibi) | TTS | 1.4 GB | Apache-2.0 | no | `f5` | Moroccan |
| [`habibi-alg`](#habibi) | TTS | 1.4 GB | Apache-2.0 | no | `f5` | Algerian |
| [`chatterbox-ar`](#chatterbox-ar) | TTS | 3.2 GB | MIT | no | `chatterbox` | MSA |
| [`lahgtna`](#lahgtna) | TTS | 3.2 GB | MIT | no | `chatterbox` | Egyptian, Gulf, Iraqi, Levantine, Maghrebi, Sudanese |
| [`lahgtna-v0`](#lahgtna) | TTS | 3.2 GB | MIT | no | `chatterbox` | Egyptian, Gulf, Iraqi, Maghrebi |
| [`voxcpm2`](#voxcpm2) | TTS | 5.0 GB | Apache-2.0 | no | `voxcpm` | MSA |
| [`whisper-turbo`](#whisper-turbo) ★ | STT | 1.6 GB | MIT | no | | multilingual |
| [`whisper-small`](#whisper-small) | STT | 490 MB | MIT | no | | multilingual |
| [`whisper-medium`](#whisper-medium) | STT | 1.5 GB | MIT | no | | multilingual |
| [`whisper-large-v3`](#whisper-large-v3) | STT | 3.1 GB | MIT | no | | multilingual |
| [`whisper-dialectal`](#whisper-dialectal) | STT | 3.1 GB | Apache-2.0 | no | | 13 Arabic dialects |
| [`qwen3-asr`](#qwen3-asr) | STT | 4.1 GB | Apache-2.0 | no | `qwen` | multilingual |
| [`sirocco-asr`](#sirocco-asr) | STT | 4.3 GB | **CC-BY-NC-4.0** | no | `sirocco` | MSA, Gulf, Egyptian, Levantine, Maghrebi, Yemeni, Iraqi |
| [`cohere-ar`](#cohere-ar) | STT | 4.1 GB | Apache-2.0 | **yes** | `cohere` | MSA, Gulf, Egyptian, Levantine, Maghrebi |

★ default for its task (`RAWI_DEFAULT_TTS`, `RAWI_DEFAULT_STT`). Sizes are download sizes; the
TTS sizes for tiny-voca models include the 86 MB CATT diacritizer, which is downloaded with each
model.

The base install runs every model without an **Extra**. The others need an optional set of
dependencies that includes PyTorch; see [Optional extras](../getting-started/installation.md#optional-extras).

---

## Text to speech

### tiny-voca-ar

<span dir="rtl">نموذج تحويل نص إلى كلام بالعربية الفصحى، صغير وسريع على المعالج</span>

Tiny, fast Modern Standard Arabic TTS that runs comfortably on any CPU. The default TTS model.

| | |
| --- | --- |
| Source | [oddadmix/tiny-voca-arabic](https://huggingface.co/oddadmix/tiny-voca-arabic) @ `a0123ed` |
| Engine | `tiny_voca_onnx` (ONNX Runtime, CPU) |
| Voices | `0` / `a000` |
| Sample rate | 24 kHz |
| Speed | 0.25 to 4.0 |
| Extras | CATT diacritizer ([abjadai/catt](https://github.com/abjadai/catt), Apache-2.0) downloaded with the model |

```bash
rawi run tiny-voca-ar "مرحبًا بكم" -o out.wav
```

### tiny-voca-ar-v2

<span dir="rtl">الإصدار 2.1 من tiny-voca-arabic: ثمانية أصوات فصحى (مساعد، أخبار، قصص، إعلانات)</span>

Version 2.1 of tiny-voca-arabic, with eight MSA voices in four styles. Same front end as
`tiny-voca-ar`.

| | |
| --- | --- |
| Source | [oddadmix/tiny-voca-arabic-v2.1](https://huggingface.co/oddadmix/tiny-voca-arabic-v2.1) @ `8562a4e` |
| Engine | `tiny_voca_onnx` |
| Voices | `a000`, `am6` (assistant) · `nf2`, `nm2` (news) · `sf1`, `sm3` (story) · `pf4`, `pm2` (promo); or ids `0` to `7` |
| Sample rate | 24 kHz |

```bash
rawi run tiny-voca-ar-v2 "إليكم نشرة الأخبار" --voice nf2 -o news.wav
```

### tiny-voca-saudi

<span dir="rtl">صوت سعودي (رجل) مبني على tiny-voca-arabic، يقرأ بلا إعراب كما يتكلم السعوديون</span>

A Saudi male voice fine-tuned from tiny-voca-arabic. It reads without the optional MSA case
endings (the `case_endings: false` option), the way Saudi speakers do.

| | |
| --- | --- |
| Source | [Messam174/tiny-voca-arabic-TTS-saudi](https://huggingface.co/Messam174/tiny-voca-arabic-TTS-saudi) @ `6ec34ec` |
| Engine | `tiny_voca_onnx` |
| Voices | `0` / `saudi-male` |
| Sample rate | 24 kHz |

### supertonic-3

<span dir="rtl">نموذج Supertonic 3 لتحويل النص إلى كلام بعشرة أصوات جاهزة، سريع على المعالج</span>

Supertone's multilingual TTS with ten preset voices, at 44.1 kHz. Ranked second for Arabic on
the Open TTS Leaderboard (WER 4.45). It reads text directly (no diacritizer or phonemizer).

| | |
| --- | --- |
| Source | [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3) @ `3cadd1e` |
| Engine | `supertonic_onnx` (four ONNX graphs, CPU) |
| Voices | `M1`-`M5` (`male-1`…`male-5`), `F1`-`F5` (`female-1`…`female-5`); default `M1` |
| Sample rate | 44.1 kHz |
| Speed | 0.5 to 2.0 |
| Languages | 31 (Arabic by default) |
| License | OpenRAIL-M: read the use restrictions on the model page |

In this version Rawi always reads Arabic with the default quality setting (8 steps); the
language, steps and seed options are not exposed through the CLI or API yet. Pitch options are
ignored. Custom voice styles (voice cloning) are not supported.

```bash
rawi run supertonic-3 "أهلًا وسهلًا بكم" --voice F2 -o welcome.wav
```

### tiny-voca-ar-en

<span dir="rtl">فصحى مع كلمات إنجليزية في الجملة نفسها (اجتماع الـ team على Zoom)، صوتان: رجل وامرأة</span>

Modern Standard Arabic with English words mixed into the same sentence (code-switching), the
way people talk about work and technology. English words are read in English, `الـ` before an
English word is kept, and digits inside English names (`iPhone 15`) stay English.

| | |
| --- | --- |
| Source | [oddadmix/tiny-voca-arabic-code-switching](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching) @ `3b44d63` |
| Engine | `tiny_voca_cs_onnx` (ONNX Runtime, CPU) with a vendored English phonemizer (dizione) |
| Voices | `0` / `arcs_male` (default), `1` / `arcs_female` |
| Sample rate | 24 kHz |
| Speed | 0.25 to 4.0 |

```bash
rawi run tiny-voca-ar-en "اجتماع الـ team غدا على Zoom" --voice arcs_female -o meeting.wav
```

---

## Text to speech with PyTorch (optional extras)

These models come from the [Arabic TTS Arena](https://huggingface.co/spaces/Navid-AI/Arabic-TTS-Arena)
and run on PyTorch, so each engine lives behind its own extra. They share the same behavior:

- **Device**: CUDA, then Apple MPS, then the CPU, with automatic fallback (`rawi ps` shows the
  device). They are much slower than the ONNX models on a CPU; a GPU or Apple Silicon helps.
- **Text**: normalized, numbers read out in Arabic words, split into sentences and generated one
  sentence at a time (that is what streaming sends).
- **Speed**: honored by the F5 (SILMA, Habibi) and Kokoro (Nabra) engines, from 0.5 to 2.0.
  Chatterbox and VoxCPM ignore it and add a warning.
- **Repeatable output**: the engines accept a `seed` option, which is not exposed through the
  CLI or API yet.

!!! warning "The `chatterbox` extra can't share an install with the others"
    Chatterbox pins its own versions of PyTorch and Transformers, so `rawi[chatterbox]` can't be
    installed together with `cohere`, `qwen`, `voxcpm`, `f5` or `kokoro`. Install it in a
    separate tool environment if you need both (see
    [Installation](../getting-started/installation.md#optional-extras)).

### nabra

<span dir="rtl">نبرة: نموذج Kokoro صغير (82 مليون معامل) بصوت نسائي فصيح، سريع على المعالج</span>

Nabra-82M: a small Kokoro (StyleTTS 2) fine-tune with one female MSA voice. The fastest of the
PyTorch models, and fine on a CPU.

| | |
| --- | --- |
| Source | [oddadmix/Nabra-82M-v0.1](https://huggingface.co/oddadmix/Nabra-82M-v0.1) @ `adf6abf` |
| Engine | `kokoro` (`rawi[kokoro]`): CATT diacritizer + espeak-ng phonemes |
| Voices | `af_msa` / `female` |
| Sample rate | 24 kHz |
| License | Apache-2.0 weights; espeak-ng and phonemizer-fork in the extra are GPL-3.0 |

### silma-tts

<span dir="rtl">SILMA TTS: نموذج عربي-إنجليزي خفيف (150 مليون معامل) من سلمى، فصحى مع تشكيل تلقائي</span>

SILMA TTS v1 Small: a light (150M) Arabic/English F5-TTS model for MSA, with automatic tashkeel.

| | |
| --- | --- |
| Source | [silma-ai/silma-tts](https://huggingface.co/silma-ai/silma-tts) @ `226dd7a` |
| Engine | `f5_tts` (`rawi[f5]`), Vocos vocoder downloaded with the model |
| Voice | one fixed voice (from the model's reference clip) |
| Sample rate | 24 kHz |

### habibi

<span dir="rtl">Habibi: نماذج F5-TTS متخصصة في الفصحى واللهجات المصرية والعراقية والمغربية والجزائرية</span>

Habibi-TTS: F5-TTS models each specialized in one variety of Arabic. Each speaks in the voice of
its built-in reference clip, recorded in that dialect.

| Model | Variety |
| --- | --- |
| `habibi-msa` | Modern Standard Arabic |
| `habibi-egy` | Egyptian |
| `habibi-irq` | Iraqi |
| `habibi-mar` | Moroccan (Darija) |
| `habibi-alg` | Algerian |

| | |
| --- | --- |
| Source | [SWivid/Habibi-TTS](https://huggingface.co/SWivid/Habibi-TTS) @ `3ad11a1` |
| Engine | `f5_tts` (`rawi[f5]`) |
| Sample rate | 24 kHz |

```bash
rawi run habibi-egy "ازيك عامل ايه النهارده؟" -o egy.wav -y
```

### chatterbox-ar

<span dir="rtl">Chatterbox Multilingual V3 من Resemble AI: كلام طبيعي بالعربية و22 لغة أخرى</span>

Chatterbox Multilingual V3 by Resemble AI: natural, expressive speech in Arabic and 22 more
languages, with one built-in voice.

| | |
| --- | --- |
| Source | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) @ `5bb1f6e` |
| Engine | `chatterbox` (`rawi[chatterbox]`) |
| Sample rate | 24 kHz |

### lahgtna

<span dir="rtl">لهجتنا: نموذج Chatterbox مدرب على لهجات عربية</span>

Lahgtna ("our dialect"): Chatterbox fine-tuned on Arabic dialects. `lahgtna` (version 2.0)
covers Egyptian, Saudi, Moroccan, Iraqi, Levantine, Sudanese, Libyan and Tunisian speech;
`lahgtna-v0` is the first version, kept for comparison.

| | |
| --- | --- |
| Source | [oddadmix/lahgtna-chatterbox-v1](https://huggingface.co/oddadmix/lahgtna-chatterbox-v1) @ `6b37e50`, [v0](https://huggingface.co/oddadmix/lahgtna-chatterbox-v0) @ `828f6fd` |
| Engine | `chatterbox` (`rawi[chatterbox]`) |
| Sample rate | 24 kHz |

### voxcpm2

<span dir="rtl">VoxCPM 2 من OpenBMB: نموذج 2B بجودة 48 كيلوهرتز، يصمم الصوت من وصف نصي</span>

VoxCPM 2 by OpenBMB: a 2B-parameter model at 48 kHz that designs its voice from a short text
description. A GPU is recommended.

| | |
| --- | --- |
| Source | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) @ `7936080` |
| Engine | `voxcpm` (`rawi[voxcpm]`) |
| Voices | `male`, `female`, `narrator`, `news`, or your own description in parentheses |
| Sample rate | 48 kHz |

The preset voices are descriptions, so the same name gives a similar voice every time. Pass your
own description (English works best) as the voice:

```bash
rawi run voxcpm2 "كان يا ما كان في قديم الزمان" --voice "(An old man, slow and deep voice)" -o story.wav
```

---

## Speech to text

### whisper-turbo

<span dir="rtl">نموذج Whisper Turbo للتعرف على الكلام، لا يحتاج إلى رمز دخول</span>

OpenAI's Whisper large-v3 turbo in CTranslate2 format (faster-whisper). Good accuracy at high
speed, no sign-in needed. The default STT model.

| | |
| --- | --- |
| Source | [deepdml/faster-whisper-large-v3-turbo-ct2](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2) @ `4df90f7` |
| Engine | `faster_whisper` (CPU, int8) |
| Languages | Arabic, English and ~100 more; `auto` detection |

### whisper-small

<span dir="rtl">نموذج Whisper صغير للأجهزة محدودة الذاكرة</span>

Whisper small, for machines with little memory. Less accurate on Arabic than the larger models.
Source: [Systran/faster-whisper-small](https://huggingface.co/Systran/faster-whisper-small) @ `536b066`.

### whisper-medium

<span dir="rtl">نموذج Whisper متوسط الحجم، حل وسط بين الدقة والسرعة</span>

A middle ground between small and turbo.
Source: [Systran/faster-whisper-medium](https://huggingface.co/Systran/faster-whisper-medium) @ `08e178d`.

### whisper-large-v3

<span dir="rtl">نموذج Whisper large-v3 الكامل، أدق قليلًا من Turbo في العربية لكنه أبطأ</span>

The full Whisper large-v3: a little more accurate than turbo on Arabic (average WER 36.86 against
40.05 on the Open Universal Arabic ASR Leaderboard), but slower.
Source: [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) @ `edaa852`.

### whisper-dialectal

<span dir="rtl">Whisper large-v3 مدرب على 13 لهجة عربية، الأدق في اللهجات (وأضعف قليلًا في الفصحى)</span>

Whisper large-v3 fine-tuned on 13 Arabic dialects (Gulf, Egyptian, Iraqi, Levantine, Maghrebi,
Sudanese, Yemeni and more). The best choice for dialect speech; slightly weaker on formal MSA.

| | |
| --- | --- |
| Source | [SohailElsek/whisper-large-v3-arabic-dialectal-v2-ct2](https://huggingface.co/SohailElsek/whisper-large-v3-arabic-dialectal-v2-ct2) @ `ae3724b` |
| Based on | [oddadmix/whisper-large-v3-arabic-dialectal-v2](https://huggingface.co/oddadmix/whisper-large-v3-arabic-dialectal-v2) |
| Engine | `faster_whisper` |

### qwen3-asr

<span dir="rtl">نموذج Qwen3-ASR للتعرف على الكلام، أدق من Whisper في العربية ولا يحتاج إلى رمز دخول</span>

Qwen3-ASR 1.7B: more accurate than Whisper on Arabic (average WER 33.36 on the Open Universal
Arabic ASR Leaderboard), open and ungated. Needs the `qwen` extra.

| | |
| --- | --- |
| Source | [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) @ `bcd2b5b` |
| Engine | `qwen3_asr` (PyTorch + Transformers ≥ 5.13) |
| Device | CUDA → Apple MPS → CPU, with automatic fallback |
| Languages | 30, including Arabic and English; `auto` detection |
| Long audio | Split at quiet points into pieces of at most 60 s |

```bash
uv tool install --force "rawi[qwen] @ git+https://github.com/OmarSalah26/RAWI"
rawi pull qwen3-asr
rawi run qwen3-asr interview.wav
```

### sirocco-asr

<span dir="rtl">أدق نموذج مفتوح للتعرف على الكلام العربي ولهجاته، بعلامات الترقيم (للاستخدام غير التجاري فقط)</span>

Sirocco-ASR-v1 by AI71: a 2.1B-parameter fine-tune of Cohere Transcribe Arabic with an added CTC
head. First on the Open Universal Arabic ASR Leaderboard (average WER 19.35, CER 6.91, as
reported by its authors). It transcribes MSA and Gulf, Egyptian, Levantine, Maghrebi, Yemeni and
Iraqi speech without being told the dialect, and writes punctuated text without diacritics.

!!! warning "Non-commercial license"
    The weights are CC-BY-NC-4.0: personal, research and other non-commercial use only. For
    commercial use, contact AI71.

| | |
| --- | --- |
| Source | [AI71ai/Sirocco-ASR-v1](https://huggingface.co/AI71ai/Sirocco-ASR-v1) @ `9a34ecf` |
| Engine | `sirocco_asr` (PyTorch + Transformers ≥ 5.14.1) |
| Remote code | The repo's `modeling_hybrid.py` (its beam search + CTC rescoring decoder) runs with `trust_remote_code`, from the pinned commit only |
| Device | CUDA → Apple MPS → CPU, with automatic fallback. CPU loads float32 (~9 GB of memory) and is slow |
| Languages | Arabic (`auto` means `ar`) |
| Long audio | Split at quiet points into pieces of at most 35 s by the model's processor |
| Options | `digits: true` writes numbers as digits; `latin: true` keeps more foreign words in Latin letters. Set them under `options:` in a `models.local.yaml` entry |

```bash
uv tool install --force "rawi[sirocco] @ git+https://github.com/OmarSalah26/RAWI"
rawi pull sirocco-asr
rawi run sirocco-asr interview.wav
```

### cohere-ar

<span dir="rtl">أدق نموذج للتعرف على الكلام العربي ولهجاته (يتطلب قبول الشروط)</span>

Cohere Transcribe Arabic: the best Arabic accuracy, across MSA and the main dialect groups. Gated
on Hugging Face (accept the terms and set `HF_TOKEN`) and needs the `cohere` extra.

| | |
| --- | --- |
| Source | [CohereLabs/cohere-transcribe-arabic-07-2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026) @ `c3e911b` |
| Engine | `cohere_asr` (PyTorch + Transformers ≥ 5.4) |
| Device | CUDA → Apple MPS → CPU, BF16 on GPU, FP32 on CPU |
| Languages | Arabic, English (no `auto` detection) |

```bash
uv tool install --force "rawi[cohere] @ git+https://github.com/OmarSalah26/RAWI"
export HF_TOKEN=hf_...
rawi pull cohere-ar
rawi run cohere-ar meeting.wav
```

---

## Using another revision

`rawi pull <model>:<revision>` downloads a different commit, tag or branch than the pinned one,
for example `rawi pull tiny-voca-ar:main`. Results may differ from the tested version.

## Adding your own models

You can add models without changing Rawi's code if an existing engine can run them: write an
entry in `~/.rawi/models.local.yaml`. See [Adding a model](../contributing/adding-a-model.md).
