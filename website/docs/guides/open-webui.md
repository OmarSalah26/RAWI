# Open WebUI

[Open WebUI](https://openwebui.com) is a popular chat interface for local LLMs (for example with
Ollama). With Rawi as its voice engine, you can speak to your model in Arabic and hear its answers
read aloud, all on your own machine.

## Easiest: Docker Compose

From a clone of the Rawi repository:

```bash
docker compose -f docker/docker-compose.yml --profile webui up -d
docker compose -f docker/docker-compose.yml exec rawi rawi pull tiny-voca-ar
docker compose -f docker/docker-compose.yml exec rawi rawi pull whisper-turbo
```

Open <http://localhost:3000>. Speech-to-text and text-to-speech are already pointed at Rawi.

!!! note
    Open WebUI reads its `AUDIO_*` settings only on its first start. To change them later, use
    **Admin Panel > Settings > Audio**, or set `ENABLE_PERSISTENT_CONFIG=false`.

## Manual setup

If Open WebUI is already running:

1. Start Rawi: `rawi serve` (natively) or the Rawi container.
2. In Open WebUI, open **Admin Panel > Settings > Audio**.
3. **Speech-to-Text (STT)**
    - Engine: **OpenAI**
    - API Base URL: `http://<rawi-host>:11435/v1`
    - API Key: anything (or your `RAWI_API_KEY`)
    - Model: `whisper-turbo` (or `whisper-dialectal`, `qwen3-asr`, `cohere-ar`)
4. **Text-to-Speech (TTS)**
    - Engine: **OpenAI**
    - API Base URL: `http://<rawi-host>:11435/v1`
    - API Key: anything (or your `RAWI_API_KEY`)
    - Model: `tiny-voca-ar` (or `tiny-voca-ar-v2`, `tiny-voca-saudi`, `supertonic-3`)
    - Voice: `default`, or a voice id such as `nf2` or `F1`
5. Save, then click the microphone in a chat.

Which host to use:

| Open WebUI runs… | Rawi runs… | Base URL |
| --- | --- | --- |
| natively | natively | `http://127.0.0.1:11435/v1` |
| in Docker | natively on the same Mac/PC | `http://host.docker.internal:11435/v1` |
| in Docker Compose | in the same Compose project | `http://rawi:11435/v1` |

If Open WebUI runs in Docker and Rawi natively on Linux, start Rawi with
`rawi serve --host 0.0.0.0` (and set `RAWI_API_KEY`), or run the Open WebUI container with
`--add-host=host.docker.internal:host-gateway`.

## Tips

- Pull the models before your first chat, so the first voice message doesn't wait for a
  download.
- Long answers are read sentence by sentence.
- Unknown voice names (`alloy`, …) fall back to the model's default voice, so the setup works even
  if you leave Open WebUI's default voice.
- Raise `RAWI_KEEP_ALIVE` (for example `30m`) to keep models loaded through a conversation.
