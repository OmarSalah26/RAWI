# CLI reference

```text
rawi [COMMAND] [ARGS] [OPTIONS]
```

Run `rawi --help` or `rawi <command> --help` for the built-in help. Every command that fails
prints what went wrong and a `Fix:` line with the command to run, and exits with status 1.

| Command | What it does |
| --- | --- |
| [`rawi run`](#rawi-run) | Speak text (TTS) or transcribe an audio file (STT) once |
| [`rawi pull`](#rawi-pull) | Download a model |
| [`rawi list`](#rawi-list) | List downloaded models |
| [`rawi models available`](#rawi-models-available) | List every model in the library |
| [`rawi show`](#rawi-show) | Show a model's details |
| [`rawi rm`](#rawi-rm) | Delete a downloaded model |
| [`rawi serve`](#rawi-serve) | Start the API server |
| [`rawi ps`](#rawi-ps) | Show models loaded in the running server |
| [`rawi version`](#rawi-version) | Print the version |

## `rawi run`

```text
rawi run MODEL [TEXT] [OPTIONS]
```

Runs a model once. What `TEXT` means depends on the model's task:

- **TTS model**: the text to speak, in quotes, or `-f file.txt`.
- **STT model**: the path to an audio file.

If the model is not downloaded, `rawi run` offers to pull it (`-y` pulls without asking). If
`rawi serve` is running on the configured host and port, the request goes to the server, which
reuses an already loaded model. Otherwise the model runs in the CLI process.

| Option | Applies to | Default | Description |
| --- | --- | --- | --- |
| `-o`, `--output PATH` | TTS | `speech.wav` | Where to write the WAV file |
| `-f`, `--file PATH` | TTS | | Read the text from a UTF-8 file (instead of `TEXT`) |
| `--voice TEXT` | TTS | model default | Voice id or name (see [voices](../guides/text-to-speech.md#voices)) |
| `--speed FLOAT` | TTS | `1.0` | Higher is faster |
| `--pitch FLOAT` | TTS | `0.0` | Pitch shift in semitones |
| `--play` | TTS | off | Play the result when done (macOS `afplay`) |
| `--language TEXT` | STT | `ar` | Language code, or `auto` to detect |
| `--format TEXT` | STT | `text` | `text` or `json` (with language, duration, segments) |
| `-y`, `--yes` | both | off | Pull the model without asking |
| `--local` | both | off | Run in this process even if a server is running |

Examples:

```bash
rawi run tiny-voca-ar "صباح الخير" -o morning.wav
rawi run tiny-voca-ar -f article.txt -o article.wav --speed 1.1
rawi run tiny-voca-ar-v2 "قصة قبل النوم" --voice sf1 --play
rawi run whisper-turbo call.mp3 --format json > call.json
rawi run qwen3-asr lecture.m4a --language auto --local
```

The TTS summary line goes to standard output; warnings (for example a skipped Latin word or an
unknown voice) go to standard error. For STT, the transcript goes to standard output and the
timing line to standard error, so `> file.txt` captures only the text.

## `rawi pull`

```text
rawi pull MODEL[:REVISION]
```

Downloads a model and its assets into `RAWI_HOME/models/<name>/`, with a progress bar. Without a
revision, the commit pinned in the manifest is used. `:REVISION` overrides it with another commit,
tag or branch.

```bash
rawi pull whisper-turbo
rawi pull tiny-voca-ar:main          # latest commit instead of the pinned one
HF_TOKEN=hf_... rawi pull cohere-ar  # gated model
```

Pulling a model that needs an optional extra (`cohere-ar`, `qwen3-asr`, `sirocco-asr`) fails with the install
command if the extra is missing. Pulling again re-checks the files and is quick when nothing
changed.

## `rawi list`

Lists downloaded models with task, size, revision and when they were pulled.

```text
NAME           TASK  SIZE    REVISION      PULLED AT
tiny-voca-ar   tts   115 MB  a0123ed20dac  2026-12-03T05:12:44+00:00
whisper-turbo  stt   1.6 GB  4df90f753211  2026-12-03T05:15:10+00:00
```

## `rawi models available`

Lists every model in the library (built-in plus your
[`models.local.yaml`](../contributing/adding-a-model.md#2-try-it-locally)), with size, license,
whether it is gated, and whether you have it. `*` marks the default model for each task.

## `rawi show`

```bash
rawi show MODEL
```

Prints everything Rawi knows about a model: task, engine, Hugging Face repo and pinned revision,
languages, dialects, voices, sample rate, size, license, gating, required extra, English and
Arabic descriptions, and whether (and where) it is downloaded.

## `rawi rm`

```bash
rawi rm MODEL [-y]
```

Deletes a downloaded model's files after asking for confirmation (`-y` skips the question).

## `rawi serve`

```bash
rawi serve [--host HOST] [--port PORT] [--keep-alive DURATION] [--device auto|cpu|mps]
```

Starts the OpenAI-compatible server. Options override the matching
[environment variables](configuration.md). See [Running the server](../guides/server.md).

| Option | Default | |
| --- | --- | --- |
| `--host` | `127.0.0.1` | Bind address. Use `0.0.0.0` to accept connections from other machines |
| `--port` | `11435` | Port |
| `--keep-alive` | `5m` | How long a model stays loaded after its last request (`30s`, `10m`, `1h`, `0`, `-1`) |
| `--device` | `auto` | `cpu` forces the CPU; `mps` asks for the Apple GPU (Cohere, Qwen3) |

Stop it with ++ctrl+c++. Loaded models are unloaded cleanly on shutdown.

## `rawi ps`

Shows the models loaded in the running server: name, task, device, memory estimate, when it will
unload, and how many requests are in flight. Exits with status 1 if no server is running.

## `rawi version`

```bash
rawi version      # rawi 0.0.1
```

## Exit codes

| Code | Meaning |
| --- | --- |
| 0 | Success |
| 1 | A Rawi error (the message and the fix are printed), a declined prompt, or `rawi ps` without a server |
| 2 | Invalid command-line usage (unknown option, missing argument) |
