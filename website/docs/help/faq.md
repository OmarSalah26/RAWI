# FAQ

### Is Rawi really offline?

Yes, after the models are downloaded. `rawi pull` contacts Hugging Face (and GitHub, for the
CATT diacritizer) to download files. Synthesis and transcription happen entirely on your machine,
and Rawi itself collects no telemetry.

### Do I need a GPU?

No. Every TTS model and every Whisper model runs on the CPU, and they are fast on modern laptops
and Apple Silicon. `qwen3-asr` and `cohere-ar` use a GPU (CUDA or Apple MPS) if one is available,
and also work on the CPU, more slowly.

### Do I need an OpenAI or Hugging Face account?

No OpenAI account at all. A Hugging Face account and token are needed only for the gated
`cohere-ar` model.

### How is Rawi related to Ollama?

Rawi borrows Ollama's workflow (`pull`, `run`, `serve`, `ps`, `keep_alive`) for speech instead of
text. It is a separate project. Rawi uses port 11435 so it can run next to Ollama on 11434, and
the two pair well: Ollama for the LLM, Rawi for the voice, Open WebUI on top.

### Which dialects are supported?

- **Text to speech**: Modern Standard Arabic (`tiny-voca-ar`, `tiny-voca-ar-v2`,
  `supertonic-3`) and Saudi Gulf Arabic (`tiny-voca-saudi`).
- **Speech to text**: all models handle MSA. For dialects, use `whisper-dialectal` (13 dialects),
  `cohere-ar` (Gulf, Egyptian, Levantine, Maghrebi) or `qwen3-asr`.

### Can I clone a voice?

No. Rawi offers each model's preset voices only, and voice cloning is not planned for v1.

### Can I use the audio commercially?

That depends on the model's license, not on Rawi (which is Apache-2.0). tiny-voca models are
Apache-2.0; `supertonic-3` is OpenRAIL-M, which permits commercial use with use restrictions.
Check the model page linked in the [catalog](../reference/models.md). In all cases, disclose that
the voice is synthetic.

### Does Rawi translate?

No. Transcription stays in the spoken language. `/v1/audio/translations` returns 501.

### Can I use English or other languages?

Whisper and Qwen3 transcribe many languages; set `--language` or use `auto`. For speech, the
tiny-voca models read Arabic only. `supertonic-3` supports 31 languages, but Rawi v1 always reads
Arabic with it.

### How much memory do I need?

Roughly the model's download size, plus about 1 GB for Rawi and Python. Running the defaults
(`tiny-voca-ar` and `whisper-turbo`) together takes about 2 to 3 GB. Use
`RAWI_MAX_LOADED_MODELS=1` and `whisper-small` on small machines.

### Where are models stored, and can I move them?

In `~/.rawi/models/`. Set `RAWI_HOME` to use another folder; you can copy the whole folder to
another machine.

### Does it work on Windows?

Not tested yet. Use Docker or WSL 2.

### Can several apps use the server at once?

Yes. Requests to different models run in parallel. Requests to the same model are queued, one at
a time by default (`RAWI_NUM_PARALLEL` raises that).

### How do I report a bad transcription or pronunciation?

[Open an issue](https://github.com/OmarSalah26/RAWI/issues) with the text or a short audio clip,
the model name, and what you expected.
