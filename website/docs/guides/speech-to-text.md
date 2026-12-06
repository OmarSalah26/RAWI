# Speech to text

Rawi transcribes Arabic audio, from formal MSA to everyday dialects, with seven STT models.

## Choosing a model

| Model | Best for | Size | Needs | Device |
| --- | --- | --- | --- | --- |
| `whisper-turbo` (default) | Good all-round accuracy and speed | 1.6 GB | | CPU |
| `whisper-small` | Low-memory machines, quick drafts | 490 MB | | CPU |
| `whisper-medium` | Between small and turbo | 1.5 GB | | CPU |
| `whisper-large-v3` | A bit more accurate than turbo, slower | 3.1 GB | | CPU |
| `whisper-dialectal` | Gulf, Egyptian, Levantine, Iraqi, Maghrebi, Sudanese, Yemeni speech | 3.1 GB | | CPU |
| `qwen3-asr` | Higher accuracy on Arabic, ungated | 4.1 GB | `rawi[qwen]` | CUDA, MPS or CPU |
| `sirocco-asr` | Highest open accuracy on Arabic and dialects, punctuated; **non-commercial** | 4.3 GB | `rawi[sirocco]` | CUDA, MPS or CPU (slow) |
| `cohere-ar` | Best Arabic accuracy, MSA and dialects | 4.1 GB | `rawi[cohere]` + `HF_TOKEN` | CUDA, MPS or CPU |
| `qwencleo-asr` | Egyptian Arabic and Arabic-English code-switching (English stays in Latin script) | 4.1 GB | `rawi[qwencleo]` | CUDA, MPS or CPU |
| `egytalk-asr` | Egyptian Arabic, small and fast | 460 MB | `rawi[nemo]` | CUDA or CPU |

How to pick:

- **Just starting?** Use `whisper-turbo`. It needs nothing extra.
- **Mostly dialect** (phone calls, interviews, social media)? Try `whisper-dialectal`. It is
  slightly weaker on formal MSA.
- **Accuracy matters most** and you have 8 GB+ of memory? `qwen3-asr` (open) or `cohere-ar`
  (gated). On the Open Universal Arabic ASR Leaderboard, Qwen3-ASR scores an average WER of
  33.4 against 36.9 for whisper-large-v3 and 40.1 for whisper-turbo (lower is better).
- **Best accuracy for non-commercial use?** `sirocco-asr` is first on the same leaderboard
  (average WER 19.4) and writes punctuation. Its license (CC-BY-NC-4.0) forbids commercial use,
  and on a CPU it transcribes only a few seconds of audio per second, so a GPU or Apple MPS helps.
- **Egyptian speech?** `qwencleo-asr`, especially when English words are mixed in, or the much
  smaller `egytalk-asr`.
- **Old laptop?** `whisper-small`.

## Transcribing from the command line

```bash
rawi run whisper-turbo interview.mp3
rawi run whisper-turbo interview.mp3 --format json > interview.json
rawi run whisper-dialectal voicenote.ogg
rawi run whisper-turbo podcast.m4a --language auto
```

The transcript goes to standard output, so you can redirect it to a file. Timing information
goes to standard error.

`--format json` prints the text plus language, duration and timestamped segments:

```json
{
  "text": "مرحبا بكم في راوي.",
  "language": "ar",
  "duration_s": 2.1,
  "segments": [{"start": 0.0, "end": 2.1, "text": "مرحبا بكم في راوي."}]
}
```

## Languages

`--language` (or the API's `language` field) defaults to `ar`.

| Model | Languages | `auto` detection |
| --- | --- | --- |
| Whisper models | Arabic, English and ~100 others | yes |
| `whisper-dialectal` | Arabic | yes, but use `ar` |
| `qwen3-asr` | 30 languages including Arabic and English | yes |
| `sirocco-asr` | Arabic (MSA and dialects, with English and French words) | `auto` means `ar` |
| `cohere-ar` | Arabic, English | no |
| `qwencleo-asr` | Egyptian Arabic with English words | yes |
| `egytalk-asr` | Egyptian Arabic | `auto` means `ar` |

Rawi transcribes in the spoken language. It does not translate (`/v1/audio/translations`
returns 501).

## Audio formats

WAV, FLAC and OGG are read directly. MP3, M4A, WebM, MP4 and most other formats are decoded with
ffmpeg, so install it (`brew install ffmpeg`). Without ffmpeg you get an error that tells you
how to install it.

Any sample rate and channel count works: Rawi converts to 16 kHz mono internally. Silence at the
start and end is trimmed, and a silent file returns an empty transcript.

Uploads to the server are limited to 100 MB by default
([`RAWI_MAX_UPLOAD_MB`](../reference/configuration.md)).

## Long recordings

- Whisper models handle long files natively with built-in voice activity detection.
- `qwen3-asr` cuts recordings into pieces of at most 60 seconds at quiet points.
- `cohere-ar` uses its own long-form chunking.

## GPU and Apple Silicon

Whisper models run on the CPU (int8) everywhere. CTranslate2, the library behind faster-whisper,
has no Apple Metal backend, but it is fast on M-series CPUs.

`qwen3-asr` and `cohere-ar` try CUDA, then Apple MPS, then the CPU. If loading or a short test
inference fails on a GPU, they fall back to the next device automatically. `rawi ps` shows which
device is in use. Force the CPU with `RAWI_DEVICE=cpu`.

## Transcribing through the API

```bash
curl http://127.0.0.1:11435/v1/audio/transcriptions \
  -F file=@meeting.m4a \
  -F model=whisper-turbo \
  -F response_format=verbose_json
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")
with open("meeting.m4a", "rb") as f:
    result = client.audio.transcriptions.create(
        model="whisper-turbo", file=f, response_format="verbose_json"
    )
for seg in result.segments:
    print(f"[{seg.start:6.1f}s] {seg.text}")
```

See the [API reference](../reference/api.md#speech-to-text) for every field.
