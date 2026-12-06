# Troubleshooting

Every Rawi error ends with a `Fix:` line. Start there. This page covers the problems people hit
most often.

## Installation

??? question "`rawi: command not found` after installing"
    `uv tool install` puts commands in `~/.local/bin`. Run `uv tool update-shell`, then open a
    new terminal. With pipx, run `pipx ensurepath`.

??? question "The install fails building a package"
    Make sure you use Python 3.10 or newer (`python3 --version`). With uv, pin one explicitly:
    `uv tool install --python 3.11 "rawi-speech @ git+https://github.com/OmarSalah26/RAWI"`.

## Downloading models

??? question "`Model 'cohere-ar' is gated on Hugging Face`"
    1. Open [the model page](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026)
       while signed in and accept the terms.
    2. Create a token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).
    3. `export HF_TOKEN=hf_...` and run `rawi pull cohere-ar` again.

    Access is sometimes approved manually; wait for the confirmation email if the page says your
    request is pending.

??? question "`needs the optional 'qwen' dependencies` (or `cohere`)"
    Reinstall with the extra:
    `uv tool install --force "rawi-speech[qwen] @ git+https://github.com/OmarSalah26/RAWI"`.

??? question "A download stops or fails with `download_failed`"
    Run `rawi pull` again; finished files are not downloaded twice. Behind a corporate proxy, set
    `HTTPS_PROXY`. A checksum error on the CATT diacritizer means the file was corrupted in
    transit: delete `~/.rawi/models/<model>/catt` and pull again.

??? question "I'm running out of disk space"
    `rawi list` shows sizes; `rawi rm <model>` frees space. Move everything to a bigger drive with
    `RAWI_HOME=/path/to/drive/rawi`.

## Text to speech

??? question "`There is no Arabic text to read`"
    tiny-voca models read Arabic script only. Latin text, emoji and symbols are skipped. Write
    foreign words in Arabic letters.

??? question "A word is mispronounced"
    Add tashkeel (diacritics) to that word. Rawi keeps diacritics you write and only fills in the
    missing ones. Ending each sentence with punctuation also helps the intonation.

??? question "`speed must be between …`"
    tiny-voca models accept 0.25 to 4.0, `supertonic-3` 0.5 to 2.0.

??? question "mp3/opus/aac output fails with `ffmpeg_required`"
    Install ffmpeg (`brew install ffmpeg`, `sudo apt-get install ffmpeg`) and restart
    `rawi serve`, or ask for `wav` or `flac`.

??? question "I hear the default voice instead of the one I asked for"
    The voice name didn't match. Check `rawi show <model>` for the valid ids and names. The
    `X-Rawi-Warnings` header (or the CLI warning) says which voice was used.

## Speech to text

??? question "`ffmpeg_required` when transcribing an mp3, m4a or webm file"
    Install ffmpeg, or convert to WAV first. WAV, FLAC and OGG work without ffmpeg.

??? question "The transcript is empty"
    The file is silent or very quiet. Rawi trims silence and skips silent audio. Check the
    recording level.

??? question "Dialect speech is transcribed poorly"
    Try `whisper-dialectal`, `qwen3-asr` or `cohere-ar`. Make sure the language is `ar`, not
    `auto`, for short clips: detection on a few seconds of audio can guess wrong.

??? question "Cohere or Qwen3 runs on the CPU on my Mac"
    `rawi ps` shows the device. If loading on MPS failed, Rawi fell back to the CPU and logged
    why; run `RAWI_LOG_LEVEL=DEBUG rawi serve` to see the message. Make sure `RAWI_DEVICE` isn't
    set to `cpu`. Inside Docker on macOS there is no GPU access at all.

## Server

??? question "`address already in use` on port 11435"
    Another Rawi is already running (`rawi ps`), or something else uses the port. Pick another:
    `rawi serve --port 11500`, and set `RAWI_PORT=11500` for `rawi run` and `rawi ps` too.

??? question "`401 Missing or invalid API key`"
    `RAWI_API_KEY` is set on the server. Send `Authorization: Bearer <key>`, or pass
    `api_key="<key>"` to the OpenAI SDK.

??? question "Open WebUI in Docker can't reach Rawi"
    Inside a container, `127.0.0.1` is the container itself. Use
    `http://host.docker.internal:11435/v1`. On Linux, also start Rawi with
    `--host 0.0.0.0` or add `--add-host=host.docker.internal:host-gateway` to the Open WebUI
    container. See [Open WebUI](../guides/open-webui.md).

??? question "The first request is slow"
    The model loads on its first request. Later requests reuse it until `keep_alive` expires.
    Raise `RAWI_KEEP_ALIVE`, or send a short warm-up request when the server starts.

??? question "`rawi run` doesn't use my running server"
    `rawi run` looks for the server at `RAWI_HOST`:`RAWI_PORT`. If you started the server on
    another port or with an API key, set the same variables in the shell where you run
    `rawi run`.

## Still stuck?

Run the command again with `RAWI_LOG_LEVEL=DEBUG`, then
[open an issue](https://github.com/OmarSalah26/RAWI/issues) with the output, your OS, and
`rawi version`.
