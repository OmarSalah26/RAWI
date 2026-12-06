# LiveKit voice agent

[LiveKit Agents](https://docs.livekit.io/agents/) can use Rawi as the ears and the voice of a
real-time voice agent. Its OpenAI plugin talks to Rawi directly: point `base_url` at
`rawi serve`.

## 1. Start Rawi with the two models

```bash
rawi pull whisper-turbo
rawi pull tiny-voca-ar
rawi serve
```

## 2. Install LiveKit Agents

In another terminal:

```bash
pip install "livekit-agents[openai,silero]~=1.9"
```

## 3. Plug Rawi in as the `stt` and `tts`

```python
from livekit.plugins import openai

stt=openai.STT(
    model="whisper-turbo",
    language="ar",
    base_url="http://127.0.0.1:11435/v1",
    api_key="rawi",  # Rawi needs no key; the OpenAI client just needs a value
),
tts=openai.TTS(
    model="tiny-voca-ar",
    voice="default",
    base_url="http://127.0.0.1:11435/v1",
    api_key="rawi",
    response_format="pcm",  # raw audio: no mp3 encoding/decoding, smallest delay
),
```

## Complete agent

Save as `agent.py`:

```python
from livekit import agents
from livekit.agents import Agent, AgentSession
from livekit.plugins import openai, silero

RAWI = "http://127.0.0.1:11435/v1"


async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(
        vad=silero.VAD.load(),  # detects when the user stops speaking
        stt=openai.STT(
            model="whisper-turbo",
            language="ar",
            base_url=RAWI,
            api_key="rawi",  # Rawi needs no key; the OpenAI client just needs a value
        ),
        llm=openai.LLM(model="gpt-4o-mini"),  # the "brain": not part of Rawi, see below
        tts=openai.TTS(
            model="tiny-voca-ar",
            voice="default",
            base_url=RAWI,
            api_key="rawi",
            response_format="pcm",  # raw audio: no mp3 encoding/decoding, smallest delay
        ),
    )
    await session.start(
        room=ctx.room,
        agent=Agent(instructions="أنت مساعد صوتي ودود. أجب بالعربية الفصحى وبجمل قصيرة."),
    )
    await ctx.connect()
    await session.generate_reply(instructions="رحّب بالمستخدم.")


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
```

Run it:

```bash
python agent.py console    # talk to it in the terminal with your microphone
python agent.py dev        # join a LiveKit room (needs LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET)
```

## Good to know

- **The LLM is separate.** Rawi does speech only. The example uses OpenAI (`OPENAI_API_KEY`);
  to stay fully local, use Ollama instead:
  `llm=openai.LLM.with_ollama(model="qwen2.5", base_url="http://127.0.0.1:11434/v1")`.
- **`whisper-turbo` isn't a streaming STT**, so keep the `vad`: LiveKit cuts the audio at each
  pause and sends one phrase at a time to Rawi.
- **`pcm` is read as 24 kHz** unless you say otherwise. That matches `tiny-voca-ar` and most Rawi
  voices. For a voice with another rate (`rawi show <model>` lists it), pass it too, for example
  `openai.TTS(..., response_format="pcm", sample_rate=44100)`.
- **From Docker or another machine**, replace `127.0.0.1` with the Rawi host
  (`http://host.docker.internal:11435/v1` from a container) and start Rawi with
  `rawi serve --host 0.0.0.0`.

Checked with `livekit-agents` 1.9.1.
