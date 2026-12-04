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
| `cohere-ar` | Best Arabic accuracy, MSA and dialects | 4.1 GB | `rawi[cohere]` + `HF_TOKEN` | CUDA, MPS or CPU |
| `sygma-ar` | cohere-ar with Sygma's 8-best decoding: more accurate, slower | 4.1 GB | `rawi[cohere]` + `HF_TOKEN` | CUDA, MPS or CPU |
| `audar-turbo` | Top-tier dialect accuracy (custom license) | 4.7 GB | `rawi[audar]` | CUDA, MPS or CPU |
| `audar-flash` | Small and fast Audar model (custom license) | 1.6 GB | `rawi[audar]` | CUDA, MPS or CPU |
| `cohere-transcribe` | 14 languages including Arabic | 4.1 GB | `rawi[cohere]` + `HF_TOKEN` | CUDA, MPS or CPU |
| `qwen3-asr-0.6b` | Smaller, faster Qwen3-ASR | 1.6 GB | `rawi[qwen]` | CUDA, MPS or CPU |
| `whisper-large-v2`, `whisper-large-v1` | Older Whisper large versions | 3.1 GB | | CPU |
| `hubert-ar`, `speechbrain-ar` | Arabic CTC (SpeechBrain), no language model | 1.3 GB | `rawi[speechbrain]` | CUDA or CPU |
| `w2v-bert-ar`, `wav2vec2-xlsr-ar` | Arabic CTC, no language model | 1.3-2.4 GB | `rawi[ctc]` | CUDA, MPS or CPU |
| `mms-1b-all` | Meta MMS, Arabic adapter (non-commercial) | 3.9 GB | `rawi[ctc]` | CUDA, MPS or CPU |

How to pick:

- **Just starting?** Use `whisper-turbo`. It needs nothing extra.
- **Mostly dialect** (phone calls, interviews, social media)? Try `whisper-dialectal`. It is
  slightly weaker on formal MSA.
- **Accuracy matters most** and you have 8 GB+ of memory? `qwen3-asr` (open) or `cohere-ar`
  (gated). On the Open Universal Arabic ASR Leaderboard, Qwen3-ASR scores an average WER of
  33.4 against 36.9 for whisper-large-v3 and 40.1 for whisper-turbo (lower is better).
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
| `cohere-ar` | Arabic, English | no |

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
