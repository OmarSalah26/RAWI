# Text to speech

Rawi reads Arabic text aloud with one of 17 TTS models, from tiny CPU voices to large dialect models. This guide covers choosing a model,
voices, speed and pitch, long text, output formats and streaming.

## Choosing a model

### On any CPU, no extras

| Model | Best for | Voices | Sample rate | Speed range |
| --- | --- | --- | --- | --- |
| `tiny-voca-ar` (default) | Fast, clear MSA on any CPU | 1 (`a000`) | 24 kHz | 0.25 to 4.0 |
| `tiny-voca-ar-v2` | MSA with a choice of voice and style | 8 | 24 kHz | 0.25 to 4.0 |
| `tiny-voca-saudi` | Saudi (Gulf) pronunciation | 1 (`saudi-male`) | 24 kHz | 0.25 to 4.0 |
| `tiny-voca-ar-en` | MSA with English words mixed in | 2 (`arcs_male`, `arcs_female`) | 24 kHz | 0.25 to 4.0 |
| `supertonic-3` | Natural preset voices, higher fidelity | 10 | 44.1 kHz | 0.5 to 2.0 |

These run with ONNX Runtime, need no PyTorch and no Hugging Face token, and are the fastest.

### PyTorch models (optional extras, GPU or Apple Silicon recommended)

| Model | Best for | Voices | Sample rate | Extra |
| --- | --- | --- | --- | --- |
| `nabra` | Small female MSA voice, fine on a CPU | 1 (`af_msa`) | 24 kHz | `kokoro` |
| `silma-tts` | Light MSA model with automatic tashkeel | 1 | 24 kHz | `f5` |
| `habibi-msa`, `-egy`, `-irq`, `-mar`, `-alg` | One dialect each: MSA, Egyptian, Iraqi, Moroccan, Algerian | 1 each | 24 kHz | `f5` |
| `chatterbox-ar` | Natural, expressive MSA | 1 | 24 kHz | `chatterbox` |
| `lahgtna`, `lahgtna-v0` | Many dialects in one model | 1 | 24 kHz | `chatterbox` |
| `voxcpm2` | Highest fidelity, voice from a description | 4 presets or any description | 48 kHz | `voxcpm` |

### Non-commercial and Apple Silicon models

These are for trying out and personal use only: their weights don't allow commercial use.

| Model | Best for | Voices | Sample rate | Extra |
| --- | --- | --- | --- | --- |
| `habibi` | MSA and six dialects in one model; the voice picks the dialect | 7 (`msa`, `najdi`, `uae`, `egy`, `irq`, `mar`, `alg`) | 24 kHz | `f5` |
| `habibi-sau`, `habibi-uae` | Saudi (Najdi, Hijazi, Gulf voices) and Emirati | 3 and 1 | 24 kHz | `f5` |
| `arabic-f5` | MSA trained on diacritized text | 1 | 24 kHz | `f5` |
| `xtts-v2` | Multilingual with built-in speakers | 4 named, or any XTTS speaker | 24 kHz | `xtts` |
| `fasih` | Professional male MSA voice | 1 | 24 kHz | `xtts` |
| `speecht5-ar` | Small Classical Arabic model | 1 | 16 kHz | `speecht5` |
| `omnivoice` | 600+ languages, voice from tags | 4 presets | 24 kHz | `omnivoice` |
| `voxtral-tts`, `higgs-tts-3`, `fish-s2-pro` | Large recent models on a Mac with Apple Silicon | 1 each | 24 to 44.1 kHz | `mlx` |

Install the extras from [Optional extras](../getting-started/installation.md#optional-extras).
F5, Kokoro, XTTS and OmniVoice models accept speed 0.5 to 2.0; Chatterbox, VoxCPM, SpeechT5 and
the MLX models ignore speed (with a warning).
None of them use the pitch settings.

**Which one for a dialect?** Egyptian: `habibi-egy` or `lahgtna`. Iraqi: `habibi-irq` or
`lahgtna`. Moroccan / Algerian: `habibi-mar`, `habibi-alg` or `lahgtna`. Saudi: `tiny-voca-saudi`
(fast) or `lahgtna`, or `habibi-sau` for personal use. Emirati: `habibi-uae` or `habibi`
(voice `uae`), both non-commercial. Levantine and Sudanese: `lahgtna`.

## Voices

Pass `--voice` on the command line or `voice` in the API. Rawi accepts either the voice **id**
or its **name**. If you leave it out, the model's first voice is used.

=== "tiny-voca-ar-v2"

    | id | name | Style |
    | --- | --- | --- |
    | `0` | `a000` | assistant |
    | `1` | `am6` | assistant |
    | `2` | `nf2` | news |
    | `3` | `nm2` | news |
    | `4` | `sf1` | story |
    | `5` | `sm3` | story |
    | `6` | `pf4` | promo |
    | `7` | `pm2` | promo |

    In the names, the first letter is the style (a, n, s, p) and the second is female (`f`) or
    male (`m`).

    ```bash
    rawi run tiny-voca-ar-v2 "إليكم موجز الأنباء" --voice nm2 -o news.wav
    ```

=== "supertonic-3"

    | id | name |
    | --- | --- |
    | `M1` to `M5` | `male-1` to `male-5` |
    | `F1` to `F5` | `female-1` to `female-5` |

    Names are case-insensitive, so `f3` and `female-3` both work. The default is `M1`.

    ```bash
    rawi run supertonic-3 "مرحبًا، كيف يمكنني مساعدتك؟" --voice F3 -o hi.wav
    ```

=== "tiny-voca-ar-en"

    | id | name |
    | --- | --- |
    | `0` | `arcs_male` (default) |
    | `1` | `arcs_female` |

    ```bash
    rawi run tiny-voca-ar-en "اجتماع الـ team غدا على Zoom" --voice arcs_female -o meeting.wav
    ```

=== "voxcpm2"

    Presets `male`, `female`, `narrator` and `news`, or any description in parentheses
    (English works best):

    ```bash
    rawi run voxcpm2 "مرحبًا بكم" --voice "(A young woman, cheerful and fast)" -o hi.wav
    ```

=== "Single-voice models"

    `tiny-voca-ar` (`a000`), `tiny-voca-saudi` (`saudi-male`), `nabra` (`af_msa`), and the
    Chatterbox, Lahgtna, SILMA and Habibi models have one voice each; leave `--voice` out.

**OpenAI voice names.** Apps written for OpenAI send voices like `alloy` or `nova`. Rawi doesn't
fail on these: it uses the model's default voice and adds a warning (in the CLI output, or the
`X-Rawi-Warnings` response header).

## Speed and pitch

```bash
rawi run tiny-voca-ar "تمهل في القراءة" --speed 0.8 -o slow.wav
rawi run tiny-voca-ar "صوت أعلى قليلًا" --pitch 2 -o higher.wav
```

- `speed`: `1.0` is natural, higher is faster. tiny-voca models accept 0.25 to 4.0, Supertonic
  0.5 to 2.0. A value out of range returns an error that says the allowed range.
- `pitch` / `pitch_shift`: in semitones (tiny-voca models). The API also accepts `pitch_range`, a
  multiplier for intonation (`1.0` natural, lower is flatter).
- Supertonic ignores pitch settings.

## What happens to your text

Rawi prepares Arabic text before it reaches the model:

1. **Normalization**: unusual Unicode forms and spacing are cleaned up.
2. **Numbers** are spelled out in Arabic words (`25` → خمسة وعشرون).
3. **Sentences** are split at punctuation, and long sentences are split again at clauses, so the
   model never gets more than it can handle (about 500 phonemes for tiny-voca, 300 characters for
   Supertonic).
4. **Diacritization** (tiny-voca models): the CATT diacritizer adds missing tashkeel so the
   pronunciation is right. Tashkeel you write yourself is respected.
5. **Phonemes**: rule-based MSA phonemes feed the acoustic model. `tiny-voca-saudi` drops the
   optional MSA case endings (i'rab) the way Saudi speakers read.

Text in other scripts (Latin letters, for example) is skipped by the Arabic-only tiny-voca models
with a warning. To mix English words into Arabic sentences, use `tiny-voca-ar-en`.

!!! tip "Getting the best pronunciation"
    - Add tashkeel to names and ambiguous words: `عَلِم` vs `عِلْم`.
    - End sentences with punctuation; it shapes the intonation.
    - Write numbers as digits or words; both work.

## Long text

The CLI and the API accept up to 20,000 characters per request. For a book chapter, use a file:

```bash
rawi run tiny-voca-ar -f chapter1.txt -o chapter1.wav
```

Rawi synthesizes sentence by sentence and joins them with short pauses.

## Output formats

The CLI always writes WAV. The API's `response_format` accepts:

| Format | Notes |
| --- | --- |
| `wav` (default) | 16-bit PCM, mono. OpenAI's default is mp3; Rawi's is wav. |
| `flac` | lossless, smaller |
| `pcm` | raw 16-bit little-endian mono samples, no header (sample rate from the model table) |
| `mp3`, `opus`, `aac` | need [ffmpeg](../getting-started/installation.md#requirements) on the server |

## Streaming

Streaming lets playback start before the whole text is done. It is off by default and works with
every TTS model. Turn it on per request, in one of two ways:

- `"stream": true` sends raw audio bytes as they are made (`wav`, `pcm`, `mp3` or `aac`).
- `"stream_format": "sse"` sends OpenAI-style server-sent events with base64 audio.

The server splits the text into sentences, cuts sentences longer than 50 characters at commas,
and sends each piece the moment it is synthesized, so the time to the first sound depends on the
first clause, not on the length of the text. Pieces are separated by a short pause (a sentence
gap, or half of it after a clause), and the stream never ends with silence. Without streaming,
whole sentences are synthesized as before.

Raw audio with the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")
with client.audio.speech.with_streaming_response.create(
    model="tiny-voca-ar",
    voice="alloy",
    response_format="pcm",          # 24 kHz, 16-bit, mono for tiny-voca
    input="الجملة الأولى. الجملة الثانية. الجملة الثالثة.",
    extra_body={"stream": True},    # Rawi extra: stream raw audio
) as resp:
    for chunk in resp.iter_bytes():
        ...  # write to an audio device
```

Server-sent events, OpenAI's own streaming format:

```python
import base64
import json

with client.audio.speech.with_streaming_response.create(
    model="tiny-voca-ar",
    voice="alloy",
    response_format="pcm",
    input="الجملة الأولى، وهي طويلة بعض الشيء. الجملة الثانية.",
    stream_format="sse",
) as resp:
    for line in resp.iter_lines():
        if not line.startswith("data: "):
            continue
        event = json.loads(line[len("data: "):])
        if event["type"] == "speech.audio.delta":
            pcm = base64.b64decode(event["audio"])
            ...  # write to an audio device
        elif event["type"] == "speech.audio.done":
            break
```

From the command line, piped straight into a player:

```bash
curl -N http://127.0.0.1:11435/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "tiny-voca-ar", "input": "مرحبا. أهلا وسهلا.", "response_format": "pcm", "stream": true}' \
  | ffplay -f s16le -ar 24000 -ac 1 -nodisp -autoexit -
```

`flac` and `opus` cannot be streamed (the request gets a 400 error that says so). Input errors,
for example text with no Arabic in it, come back as a JSON error before any audio is sent. See
[Streaming in the API reference](../reference/api.md#streaming) for the event format and headers.

## Speaking through the server

When `rawi serve` is running, `rawi run` sends the request to the server, which keeps the model
loaded for the next call. Add `--local` to run in the CLI process instead.
