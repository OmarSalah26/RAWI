# التثبيت والبدء السريع { dir="rtl" }

<div dir="rtl" markdown>

## المتطلبات

- macOS أو Windows أو Linux (أو Docker على أي نظام).
- Python 3.10 أو أحدث (تنزّله أداة uv تلقائيًا).
- مساحة للنماذج: من 110 MB إلى 4 GB لكل نموذج.
- ffmpeg (اختياري ومستحسن) لصيغ mp3 وm4a وwebm.

## التثبيت على macOS

راوي منشور على PyPI باسم `rawi-speech` (هذا الاسم للتثبيت فقط، أما الأمر فهو `rawi`):

```bash
brew install uv ffmpeg
uv tool install rawi-speech
rawi version
```

على Linux استخدم `sudo apt-get install ffmpeg` وثبّت uv بالأمر
`curl -LsSf https://astral.sh/uv/install.sh | sh`.

## التثبيت على Windows

الخطوات نفسها: ثبّت uv و ffmpeg في PowerShell، ثم أعد
فتح PowerShell وثبّت راوي:

```powershell
winget install --id=astral-sh.uv -e
winget install --id=Gyan.FFmpeg -e
uv tool install rawi-speech
rawi version
```

الخيار `--play` يعمل على macOS فقط؛ على Windows شغّل الملف بالأمر `start hello.wav`.

## التثبيت باستخدام pip وبيئة افتراضية

إن كنت معتادًا على pip فثبّت راوي داخل بيئة افتراضية (venv)، وهي مجلد خاص يحوي راوي وكل اعتمادياته
فلا تتعارض مع مشاريع Python الأخرى.

1. **Python 3.10 أو أحدث** (الإصدار 3.11 هو المختبَر). تحقّق بالأمر `python3 --version`
   (على Windows: `py --list`). للتثبيت: `brew install python@3.11` على macOS، أو
   `winget install --id=Python.Python.3.11 -e` على Windows، أو
   `sudo apt-get install -y python3 python3-venv` على Ubuntu. وثبّت ffmpeg كما في الأعلى.
2. **أنشئ البيئة وفعّلها:**

    على macOS و Linux:

    ```bash
    python3.11 -m venv ~/.venvs/rawi
    source ~/.venvs/rawi/bin/activate
    ```

    على Windows (PowerShell):

    ```powershell
    py -3.11 -m venv $HOME\.venvs\rawi
    & $HOME\.venvs\rawi\Scripts\Activate.ps1
    ```

3. **ثبّت راوي واعتمادياته** (يثبّت pip تلقائيًا NumPy و ONNX Runtime و faster-whisper وغيرها):

    ```bash
    python -m pip install --upgrade pip
    pip install rawi-speech
    rawi version
    ```

    لإضافة نموذج أثقل: `pip install "rawi-speech[qwen]"`.

فعّل البيئة في كل نافذة طرفية جديدة قبل تشغيل `rawi`، واخرج منها بالأمر `deactivate`. للتحديث:
`pip install --upgrade rawi-speech`.

### الإضافات الاختيارية

| الإضافة | ما تتيحه | أمر التثبيت |
| --- | --- | --- |
| `qwen` | النموذج `qwen3-asr` | `uv tool install --force "rawi-speech[qwen]"` |
| `sirocco` | النموذج `sirocco-asr` (غير تجاري) | `uv tool install --force "rawi-speech[sirocco]"` |
| `cohere` | النموذج `cohere-ar` | `uv tool install --force "rawi-speech[cohere]"` |

النموذج `cohere-ar` محمي: اقبل شروطه على
[صفحته في Hugging Face](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026)،
ثم أنشئ رمز دخول وضعه في المتغير `HF_TOKEN`:

```bash
export HF_TOKEN=hf_...
rawi pull cohere-ar
```

## ١. حوّل نصًا إلى كلام

```bash
rawi pull tiny-voca-ar
rawi run tiny-voca-ar "مرحبًا بكم في راوي. كيف حالكم اليوم؟" -o hello.wav --play
```

للنصوص الطويلة ضعها في ملف:

```bash
rawi run tiny-voca-ar -f story.txt -o story.wav
```

اختر صوتًا آخر:

```bash
rawi run tiny-voca-ar-v2 "إليكم نشرة الأخبار" --voice nf2 -o news.wav -y
rawi run supertonic-3 "أهلًا وسهلًا" --voice F1 -o welcome.wav -y
```

## ٢. حوّل كلامًا إلى نص

```bash
rawi pull whisper-turbo
rawi run whisper-turbo hello.wav
```

للهجات العامية جرّب `whisper-dialectal`:

```bash
rawi run whisper-dialectal voicenote.ogg -y
```

## ٣. شغّل الخادم

```bash
rawi serve        # http://127.0.0.1:11435/v1
```

ثم من طرفية أخرى:

```bash
curl http://127.0.0.1:11435/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "tiny-voca-ar", "input": "السلام عليكم ورحمة الله"}' \
  -o salam.wav

curl http://127.0.0.1:11435/v1/audio/transcriptions \
  -F file=@salam.wav -F model=whisper-turbo
```

أو بمكتبة OpenAI في بايثون:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:11435/v1", api_key="unused")
client.audio.speech.create(
    model="tiny-voca-ar", voice="alloy", input="السلام عليكم ورحمة الله"
).write_to_file("salam.wav")

with open("salam.wav", "rb") as f:
    print(client.audio.transcriptions.create(model="whisper-turbo", file=f).text)
```

### البث (Streaming)

البث اختياري ومتاح لكل نماذج تحويل النص إلى كلام. أضف `"stream": true` لتصلك الأصوات جملةً
جملة فور جاهزيتها (والجمل الطويلة تُقسَّم عند الفواصل)، أو `"stream_format": "sse"` لأحداث
OpenAI بصيغة SSE:

```bash
curl -N http://127.0.0.1:11435/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "tiny-voca-ar", "input": "مرحبا. أهلا وسهلا.", "response_format": "pcm", "stream": true}' \
  | ffplay -f s16le -ar 24000 -ac 1 -nodisp -autoexit -
```

## ٤. Docker

```bash
docker build -f docker/Dockerfile -t rawi .
docker run -d --name rawi -p 11435:11435 -v rawi-data:/data rawi
docker exec rawi rawi pull tiny-voca-ar
```

ومع Open WebUI للمحادثة الصوتية:

```bash
docker compose -f docker/docker-compose.yml --profile webui up -d
```

ثم افتح `http://localhost:3000`.

## أوامر مفيدة

| الأمر | الوظيفة |
| --- | --- |
| `rawi models available` | كل النماذج المتاحة |
| `rawi list` | النماذج التي نزّلتها |
| `rawi show <model>` | تفاصيل نموذج: الأصوات والترخيص والحجم |
| `rawi ps` | النماذج المحمّلة في الخادم |
| `rawi rm <model>` | حذف نموذج |

المرجع الكامل بالإنجليزية: [الأوامر](../reference/cli.md)، [الواجهة البرمجية](../reference/api.md)،
[الإعدادات](../reference/configuration.md)، [حل المشكلات](../help/troubleshooting.md).

</div>
