# Quick start

This page takes about five minutes and downloads about 1.7 GB (the default TTS and STT models).
It assumes you have [installed Rawi](installation.md).

## 1. Speak Arabic text

```bash
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي. كيف حالكم اليوم؟" -o hello.wav --play
```

Rawi writes `hello.wav` and prints how long synthesis took:

```text
✓ Wrote hello.wav (3.4 s of audio in 0.41 s, 8x real time). The voice is synthetic.
```

`--play` plays the file on macOS. On Windows run `start hello.wav`; elsewhere, open `hello.wav`
in any audio player.

!!! tip
    If you skip `rawi pull`, `rawi run` asks whether to download the model first. Add `-y` to
    say yes without being asked.

Longer text? Put it in a UTF-8 file and use `-f`:

```bash
rawi run tiny-voca-ar -f story.txt -o story.wav
```

## 2. Transcribe audio

```bash
rawi pull whisper-turbo
rawi run whisper-turbo hello.wav
```

```text
مرحبا بكم في راوي. كيف حالكم اليوم؟
3.4 s of audio in 1.20 s
```

Use `--format json` for timestamps per segment, and `--language auto` to let Whisper detect the
language.

## 3. Start the API server

```bash
rawi serve
```

```text
Rawi 0.0.1 listening on http://127.0.0.1:11435 (OpenAI base URL: http://127.0.0.1:11435/v1)
```

In another terminal:

=== "curl"

    ```bash
    # Text to speech
    curl http://127.0.0.1:11435/v1/audio/speech \
      -H 'Content-Type: application/json' \
      -d '{"model": "tiny-voca-ar", "input": "السلام عليكم ورحمة الله"}' \
      -o salam.wav

    # Speech to text
    curl http://127.0.0.1:11435/v1/audio/transcriptions \
      -F file=@salam.wav -F model=whisper-turbo
    ```

=== "Python (OpenAI SDK)"

    ```python
    from openai import OpenAI

    client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")

    client.audio.speech.create(
        model="tiny-voca-ar", voice="alloy", input="السلام عليكم ورحمة الله"
    ).write_to_file("salam.wav")

    with open("salam.wav", "rb") as f:
        print(client.audio.transcriptions.create(model="whisper-turbo", file=f).text)
    ```

=== "JavaScript (OpenAI SDK)"

    ```js
    import fs from "node:fs";
    import OpenAI from "openai";

    const client = new OpenAI({ baseURL: "http://127.0.0.1:11435/v1", apiKey: "unused" });

    const speech = await client.audio.speech.create({
      model: "tiny-voca-ar", voice: "alloy", input: "السلام عليكم ورحمة الله",
    });
    fs.writeFileSync("salam.wav", Buffer.from(await speech.arrayBuffer()));

    const text = await client.audio.transcriptions.create({
      model: "whisper-turbo", file: fs.createReadStream("salam.wav"),
    });
    console.log(text.text);
    ```

While the server runs, `rawi run` sends its requests to it, so the model stays loaded between
commands. `rawi ps` shows what is loaded:

```bash
rawi ps
```

Models unload after 5 minutes without requests. Change that with `--keep-alive` or
[`RAWI_KEEP_ALIVE`](../reference/configuration.md).

## 4. Explore

```bash
rawi models available     # every model Rawi knows, downloaded or not
rawi list                 # models you have downloaded
rawi show supertonic-3    # details: voices, license, size, languages
```

Try a different voice:

```bash
rawi run tiny-voca-ar-v2 "هذه نشرة الأخبار" --voice nf2 -o news.wav -y
rawi run supertonic-3 "أهلًا وسهلًا" --voice F1 -o welcome.wav -y
```

## Where to go next

- [Text to speech guide](../guides/text-to-speech.md): voices, speed, pitch, streaming, formats.
- [Speech to text guide](../guides/speech-to-text.md): choosing a model for MSA or dialects.
- [Open WebUI](../guides/open-webui.md): talk to your local LLM in Arabic.
- [HTTP API reference](../reference/api.md): every endpoint and field.
