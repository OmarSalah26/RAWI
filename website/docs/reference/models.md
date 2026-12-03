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
| [`whisper-turbo`](#whisper-turbo) ★ | STT | 1.6 GB | MIT | no | | multilingual |
| [`whisper-small`](#whisper-small) | STT | 490 MB | MIT | no | | multilingual |
| [`whisper-medium`](#whisper-medium) | STT | 1.5 GB | MIT | no | | multilingual |
| [`whisper-large-v3`](#whisper-large-v3) | STT | 3.1 GB | MIT | no | | multilingual |
| [`whisper-dialectal`](#whisper-dialectal) | STT | 3.1 GB | Apache-2.0 | no | | 13 Arabic dialects |
| [`qwen3-asr`](#qwen3-asr) | STT | 4.1 GB | Apache-2.0 | no | `qwen` | multilingual |
| [`cohere-ar`](#cohere-ar) | STT | 4.1 GB | Apache-2.0 | **yes** | `cohere` | MSA, Gulf, Egyptian, Levantine, Maghrebi |

★ default for its task (`RAWI_DEFAULT_TTS`, `RAWI_DEFAULT_STT`). Sizes are download sizes; the
TTS sizes for tiny-voca models include the 86 MB CATT diacritizer, which is downloaded with each
model.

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
