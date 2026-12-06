# FAQ

### Is Rawi really offline?

Yes, after the models are downloaded. `rawi pull` contacts Hugging Face (and GitHub, for the
CATT diacritizer) to download files. Synthesis and transcription happen entirely on your machine,
and Rawi itself collects no telemetry.

### Do I need a GPU?

No. The base TTS models (tiny-voca, Supertonic) and every Whisper model run on the CPU, and they
are fast on modern laptops and Apple Silicon. The PyTorch models (`qwen3-asr`, `cohere-ar`, and
the F5, Chatterbox, VoxCPM, Kokoro, XTTS, SpeechT5 and OmniVoice voices) use a GPU (CUDA or Apple MPS) if one is available,
and also work on the CPU, more slowly. `voxcpm2` really wants a GPU. The `mlx` models (`voxtral-tts`,
`higgs-tts-3`, `fish-s2-pro`) run only on a Mac with Apple Silicon.

### Do I need an OpenAI or Hugging Face account?

No OpenAI account at all. A Hugging Face account and token are needed only for the gated
`cohere-ar` model.

### How is Rawi related to Ollama?

Rawi borrows Ollama's workflow (`pull`, `run`, `serve`, `ps`, `keep_alive`) for speech instead of
text. It is a separate project. Rawi uses port 11435 so it can run next to Ollama on 11434, and
the two pair well: Ollama for the LLM, Rawi for the voice, Open WebUI on top.

### Which dialects are supported?

- **Text to speech**: Modern Standard Arabic (`tiny-voca-ar`, `tiny-voca-ar-v2`, `supertonic-3`,
  `nabra`, `silma-tts`, `chatterbox-ar`, `voxcpm2`, `habibi-msa`), Arabic mixed with English
  (`tiny-voca-ar-en`), Saudi (`tiny-voca-saudi`), Egyptian (`habibi-egy`), Iraqi (`habibi-irq`),
  Moroccan (`habibi-mar`), Algerian (`habibi-alg`), and many dialects in one model (`lahgtna`).
  For personal, non-commercial use there are also `habibi` (MSA and six dialects), `habibi-sau`
  (Najdi, Hijazi, Gulf) and `habibi-uae` (Emirati).
- **Speech to text**: all models handle MSA. For dialects, use `whisper-dialectal` (13 dialects),
  `cohere-ar` (Gulf, Egyptian, Levantine, Maghrebi) or `qwen3-asr`.

### Can I clone a voice?

No. Rawi offers each model's built-in voices only. Some engines (F5, Chatterbox) can clone a
voice from a reference recording, but Rawi uses only the reference clip each model ships with and
doesn't accept your own recordings. VoxCPM 2 *designs* a new voice from a text description, which
is not a copy of a real person.

### Can I use the audio commercially?

That depends on the model's license, not on Rawi (which is Apache-2.0). tiny-voca models are
Apache-2.0, Chatterbox and Lahgtna are MIT, and SILMA, Habibi, VoxCPM 2 and Nabra are Apache-2.0;
`supertonic-3` is OpenRAIL-M, which permits commercial use with use restrictions. The `kokoro`
extra installs espeak-ng (GPL-3.0).
Check the model page linked in the [catalog](../reference/models.md). In all cases, disclose that
the voice is synthetic.

### Does Rawi translate?

No. Transcription stays in the spoken language. `/v1/audio/translations` returns 501.

### Can I use English or other languages?

Whisper and Qwen3 transcribe many languages; set `--language` or use `auto`. For speech,
`tiny-voca-ar-en` reads English words inside Arabic sentences; the other tiny-voca models read
Arabic only. `supertonic-3` supports 31 languages, but Rawi v1 always reads Arabic with it.
`chatterbox-ar` and `silma-tts` also speak English and other languages in their own right.

### How much memory do I need?

Roughly the model's download size, plus about 1 GB for Rawi and Python. Running the defaults
(`tiny-voca-ar` and `whisper-turbo`) together takes about 2 to 3 GB. Use
`RAWI_MAX_LOADED_MODELS=1` and `whisper-small` on small machines.

### Where are models stored, and can I move them?

In `~/.rawi/models/`. Set `RAWI_HOME` to use another folder; you can copy the whole folder to
another machine.

### Does it work on Windows?

Yes. Install uv, ffmpeg and Git with winget, then run the same `uv tool install` command as on
macOS; see [Installation](../getting-started/installation.md#windows). Docker and WSL 2 work too.

### Can several apps use the server at once?

Yes. Requests to different models run in parallel. Requests to the same model are queued, one at
a time by default (`RAWI_NUM_PARALLEL` raises that).

### How do I report a bad transcription or pronunciation?

[Open an issue](https://github.com/OmarSalah26/RAWI/issues) with the text or a short audio clip,
the model name, and what you expected.
