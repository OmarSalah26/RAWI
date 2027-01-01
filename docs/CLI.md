# Rawi command line

Everything you can do with the `rawi` command, from the first download to running the API server.
The [documentation website](https://omarsalah26.github.io/RAWI-docs/reference/cli/) has the same
reference.

```text
rawi                    the logo, a short intro and every command
rawi --help             the same
rawi <command> --help   one command's options
```

## The five commands you need

| I want to… | Run |
| --- | --- |
| See every model I can download | `rawi models` |
| See the models I already have | `rawi list` |
| Download a model | `rawi pull tiny-voca-ar` |
| Turn Arabic text into speech | `rawi run tiny-voca-ar "مرحبا بكم" -o hello.wav` |
| Turn an audio file into text | `rawi run whisper-turbo hello.wav` |

To use Rawi from other apps (Open WebUI, the OpenAI SDKs), start the server with `rawi serve`.

## Find a model

### All models: `rawi models`

Lists every model in the library, whether you have it or not:

```text
$ rawi models
NAME            TASK  SIZE    LICENSE     GATED  PULLED  DESCRIPTION
tiny-voca-ar*   tts   115 MB  Apache-2.0  no     ✓       Tiny Voca Arabic: small, fast MSA voice...
whisper-turbo*  stt   1.6 GB  MIT         no     ✓       Whisper large-v3 turbo (faster-whisper)...
qwen3-asr       stt   4.1 GB  Apache-2.0  no             Qwen3-ASR 1.7B: more accurate than...
...
* default for its task   ✓ downloaded
Download one: rawi pull <name>
```

How to read the table:

- **TASK**: `tts` is text to speech (it speaks), `stt` is speech to text (it transcribes).
- **`*`**: the default model for its task.
- **PULLED `✓`**: you have already downloaded it.
- **GATED `yes`**: you must accept the model's terms on Hugging Face and set `HF_TOKEN` first.

To see only one kind, add `--task tts` or `--task stt` (short form `-t`):

```bash
rawi models --task tts      # voices only
rawi models -t stt          # transcription models only
```

`rawi models available` still works and does the same thing.

### Downloaded models: `rawi list`

Lists only the models you have, with their size and when you downloaded them:

```text
$ rawi list
NAME           TASK  SIZE    REVISION      PULLED AT
tiny-voca-ar   tts   114 MB  a0123ed20dac  2026-12-03T04:49:06+00:00
whisper-turbo  stt   1.6 GB  4df90f753211  2026-12-03T04:50:22+00:00
See every model you can download: rawi models
```

`rawi list --task tts` and `rawi list --task stt` filter it the same way.

### One model in detail: `rawi show`

```bash
rawi show tiny-voca-ar-v2
```

Shows the task, voices, languages and dialects, size, license, the Hugging Face repo, whether it
needs an extra package or a token, and whether (and where) it is downloaded. Use it to find
**voice names** for `--voice`.

## Download and delete

### `rawi pull MODEL[:REVISION]`

```bash
rawi pull whisper-turbo
rawi pull tiny-voca-ar:main          # newest commit instead of the tested one
HF_TOKEN=hf_... rawi pull cohere-ar  # gated model
```

Downloads the model with a progress bar. Without `:REVISION`, Rawi uses the commit it was tested
with. If the model needs an optional extra (for example `qwen3-asr` needs `rawi-speech[qwen]`),
Rawi shows the exact install command and asks before running it:

```text
? Install them now? This can take a few minutes. [y/N]
```

`-y` / `--yes` answers yes for you. Pulling a model you already have is quick: Rawi only checks the
files.

### `rawi rm MODEL`

```bash
rawi rm tiny-voca-ar      # asks first:  ? Delete tiny-voca-ar (114 MB)? [y/N]
rawi rm tiny-voca-ar -y   # no question
```

If another downloaded model is built on the one you delete (`masry-speech` uses `voxcpm2`), it says so
before asking.

## Speak and transcribe: `rawi run`

```text
rawi run MODEL [TEXT or AUDIO FILE] [OPTIONS]
```

What the second argument means depends on the model:

- **TTS model**: the text to speak, in quotes (or `-f file.txt`).
- **STT model**: the path to an audio file (wav, mp3, m4a, ogg, flac…).

If you haven't downloaded the model, `rawi run` asks first (Enter means yes):

```text
? qwen3-asr is not downloaded (4.1 GB). Pull it now? [Y/n]
```

If `rawi serve` is running, `rawi run` sends the request to the server, which keeps the model
loaded, so it's faster. `--local` runs it in the command itself instead.

### Text to speech

```bash
rawi run tiny-voca-ar "صباح الخير"                         # writes speech.wav
rawi run tiny-voca-ar "صباح الخير" -o morning.wav --play    # choose the file, play it
rawi run tiny-voca-ar -f article.txt -o article.wav         # read a text file
rawi run tiny-voca-ar-v2 "قصة قبل النوم" --voice sf1 --speed 0.9
```

| Option | Default | What it does |
| --- | --- | --- |
| `-o`, `--output PATH` | `speech.wav` | Where to write the WAV file |
| `-f`, `--file PATH` | | Read the text from a UTF-8 file instead |
| `--voice NAME` | model default | Voice id or name (see `rawi show MODEL`) |
| `--speed FLOAT` | `1.0` | Higher is faster |
| `--pitch FLOAT` | `0.0` | Pitch shift in semitones |
| `--play` | off | Play the audio when done (macOS) |

### Speech to text

```bash
rawi run whisper-turbo call.mp3                           # prints the text
rawi run whisper-turbo call.mp3 > call.txt                # save only the text
rawi run whisper-turbo call.mp3 --format json > call.json # text, language, timings, segments
rawi run qwen3-asr lecture.m4a --language auto
```

| Option | Default | What it does |
| --- | --- | --- |
| `--language CODE` | `ar` | Language code, or `auto` to detect it (Whisper) |
| `--format text\|json` | `text` | Plain text, or JSON with segments and timings |

### Options for both

| Option | What it does |
| --- | --- |
| `-y`, `--yes` | Download the model and install missing extras without asking |
| `--local` | Run in this command even if a server is running |

## Run the API server

### `rawi serve`

```bash
rawi serve                                  # http://127.0.0.1:11435/v1
rawi serve --host 0.0.0.0 --port 8000       # reachable from other machines
rawi serve --keep-alive 30m --device cpu
```

| Option | Default | What it does |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Address to listen on (`0.0.0.0` for other machines) |
| `--port` | `11435` | Port |
| `--keep-alive` | `5m` | How long a model stays loaded after its last request (`30s`, `1h`, `0`, `-1` forever) |
| `--device` | `auto` | `cpu`, or `mps` for the Apple GPU (Cohere, Qwen3) |

Stop it with Ctrl+C. Each option can also be set with an environment variable (`RAWI_HOST`,
`RAWI_PORT`, `RAWI_KEEP_ALIVE`, `RAWI_DEVICE`). The endpoints are described in [API.md](API.md).

### `rawi ps`

Shows the models the running server has loaded: device, memory, when each will unload and how many
requests it is handling.

## Other

| Command | What it does |
| --- | --- |
| `rawi version` | Prints the version, for example `rawi 0.1.1` |

## Questions and answers

Every question has a default answer, shown in green capitals: `[Y/n]` means Enter is yes, `[y/N]`
means Enter is no. Type `y` or `n` to choose, or press Ctrl+D to cancel. Add `-y` to skip the
questions (useful in scripts).

## When something goes wrong

Every error says what went wrong and the command that fixes it:

```text
Error: Unknown model 'tiny-voca'. Did you mean: tiny-voca-ar, tiny-voca-saudi, tiny-voca-ar-v2?
Fix: rawi models
```

| Exit code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | A Rawi error (message and fix printed), a "no" answer, or `rawi ps` with no server running |
| 2 | Wrong command-line usage (unknown option, missing argument) |

**`rawi` shows no logo, or an old version?** Another copy of Rawi is first on your `PATH` (for
example in a conda environment). Run `which rawi` to see which one runs, then remove the old one
with `pip uninstall rawi-speech` in that environment.
