# النماذج { dir="rtl" }

<div dir="rtl" markdown>

كل النماذج مثبّتة على إصدار محدد في Hugging Face، فيحصل الجميع على الأوزان نفسها. اعرض تفاصيل أي
نموذج بالأمر `rawi show <model>`.

## تحويل النص إلى كلام

| النموذج | الوصف | الأصوات | الحجم | الترخيص |
| --- | --- | --- | --- | --- |
| `tiny-voca-ar` ★ | نموذج فصحى صغير وسريع على المعالج | `a000` | 115 MB | Apache-2.0 |
| `tiny-voca-ar-v2` | ثمانية أصوات فصحى: مساعد، أخبار، قصص، إعلانات | `a000` `am6` `nf2` `nm2` `sf1` `sm3` `pf4` `pm2` | 110 MB | Apache-2.0 |
| `tiny-voca-saudi` | صوت سعودي (رجل)، يقرأ بلا إعراب كما يتكلم السعوديون | `saudi-male` | 110 MB | Apache-2.0 |
| `supertonic-3` | عشرة أصوات جاهزة بجودة 44.1 kHz، سريع على المعالج | `M1`–`M5`، `F1`–`F5` | 400 MB | OpenRAIL-M |
| `tiny-voca-ar-en` | فصحى مع كلمات إنجليزية في الجملة نفسها | `arcs_male` `arcs_female` | 115 MB | Apache-2.0 |

### نماذج PyTorch (إضافات اختيارية، يُفضَّل كرت شاشة أو Apple Silicon)

| النموذج | الوصف | الحجم | الإضافة |
| --- | --- | --- | --- |
| `nabra` | نبرة: صوت نسائي فصيح، صغير وسريع | 415 MB | `rawi[kokoro]` |
| `silma-tts` | سلمى: فصحى مع تشكيل تلقائي | 2.8 GB | `rawi[f5]` |
| `habibi-msa` | حبيبي: الفصحى | 1.4 GB | `rawi[f5]` |
| `habibi-egy` | حبيبي: اللهجة المصرية | 1.4 GB | `rawi[f5]` |
| `habibi-irq` | حبيبي: اللهجة العراقية | 1.4 GB | `rawi[f5]` |
| `habibi-mar` | حبيبي: اللهجة المغربية (الدارجة) | 1.4 GB | `rawi[f5]` |
| `habibi-alg` | حبيبي: اللهجة الجزائرية | 1.4 GB | `rawi[f5]` |
| `chatterbox-ar` | Chatterbox: كلام طبيعي معبّر | 3.2 GB | `rawi[chatterbox]` |
| `lahgtna` | لهجتنا: لهجات كثيرة في نموذج واحد | 3.2 GB | `rawi[chatterbox]` |
| `lahgtna-v0` | الإصدار الأول من لهجتنا | 3.2 GB | `rawi[chatterbox]` |
| `voxcpm2` | VoxCPM 2: جودة 48 كيلوهرتز، صوت من وصف نصي | 5.0 GB | `rawi[voxcpm]` |

### نماذج غير تجارية ونماذج Apple Silicon

رخص هذه النماذج لا تسمح بالاستخدام التجاري (باستثناء `moss-tts-nano`)، فهي للتجربة والاستخدام الشخصي.

| النموذج | الوصف | الحجم | يتطلب |
| --- | --- | --- | --- |
| `habibi` | حبيبي الموحد: الفصحى وست لهجات، والصوت يحدد اللهجة | 1.4 GB | `rawi[f5]` |
| `habibi-sau` | حبيبي: السعودية (نجدي، حجازي، خليجي) | 1.4 GB | `rawi[f5]` |
| `habibi-uae` | حبيبي: اللهجة الإماراتية | 1.4 GB | `rawi[f5]` |
| `arabic-f5` | Arabic F5-TTS v2: فصحى مدرّبة على نص مشكول | 5.5 GB | `rawi[f5]` |
| `xtts-v2` | Coqui XTTS v2: متعدد اللغات بمتحدثين جاهزين | 1.9 GB | `rawi[xtts]` |
| `fasih` | فصيح: صوت ذكوري احترافي بالفصحى | 2.0 GB | `rawi[xtts]` |
| `speecht5-ar` | SpeechT5: نموذج صغير للعربية الكلاسيكية، 16 كيلوهرتز | 610 MB | `rawi[speecht5]` |
| `omnivoice` | OmniVoice: أكثر من 600 لغة، صوت من وسوم قصيرة | 3.3 GB | `rawi[omnivoice]` |
| `voxtral-tts` | Voxtral TTS من Mistral بصوت عربي ذكوري (Apple Silicon فقط) | 8.0 GB | `rawi[mlx]` |
| `higgs-tts-3` | Higgs Audio TTS 3 من Boson AI (Apple Silicon فقط) | 9.3 GB | `rawi[mlx]` |
| `fish-s2-pro` | Fish Audio S2 Pro (Apple Silicon فقط) | 11.0 GB | `rawi[mlx]` |
| `moss-tts-nano` | MOSS-TTS-Nano: صغير وسريع، Apache-2.0 (Apple Silicon فقط) | 290 MB | `rawi[mlx]` |

الإضافة `chatterbox` لا تُثبَّت مع الإضافات الأخرى في البيئة نفسها؛ التفاصيل في [صفحة التثبيت](../getting-started/installation.md#chatterbox-in-its-own-environment).

## تحويل الكلام إلى نص

| النموذج | الوصف | الحجم | يتطلب |
| --- | --- | --- | --- |
| `whisper-turbo` ★ | سريع ودقيق، لا يحتاج إلى رمز دخول | 1.6 GB | |
| `whisper-small` | صغير للأجهزة محدودة الذاكرة | 490 MB | |
| `whisper-medium` | حل وسط بين الدقة والسرعة | 1.5 GB | |
| `whisper-large-v3` | أدق قليلًا من Turbo في العربية لكنه أبطأ | 3.1 GB | |
| `whisper-dialectal` | مدرَّب على 13 لهجة عربية، الأدق في اللهجات | 3.1 GB | |
| `qwen3-asr` | أدق من Whisper في العربية، مفتوح | 4.1 GB | `rawi[qwen]` |
| `cohere-ar` | الأدق في العربية ولهجاتها | 4.1 GB | `rawi[cohere]` و`HF_TOKEN` |
| `sygma-ar` | نموذج Cohere العربي مع فك ترميز Sygma، أدق وأبطأ | 4.1 GB | `rawi[cohere]` و`HF_TOKEN` |
| `audar-turbo` | Audar ASR Turbo، من الأدق في اللهجات (رخصة خاصة) | 4.7 GB | `rawi[audar]` |
| `audar-flash` | Audar ASR Flash، صغير وسريع (رخصة خاصة) | 1.6 GB | `rawi[audar]` |
| `cohere-transcribe` | Cohere متعدد اللغات (14 لغة) | 4.1 GB | `rawi[cohere]` و`HF_TOKEN` |
| `qwen3-asr-0.6b` | Qwen3-ASR الصغير | 1.6 GB | `rawi[qwen]` |
| `whisper-large-v2`، `whisper-large-v1` | إصدارات Whisper large الأقدم | 3.1 GB | |
| `hubert-ar`، `speechbrain-ar` | نماذج CTC عربية من SpeechBrain | 1.3 GB | `rawi[speechbrain]` |
| `w2v-bert-ar`، `wav2vec2-xlsr-ar` | نماذج CTC عربية | 1.3-2.4 GB | `rawi[ctc]` |
| `mms-1b-all` | MMS من Meta مع محوّل العربية (غير تجاري) | 3.9 GB | `rawi[ctc]` |

★ النموذج الافتراضي لمهمته.

## كيف أختار؟

- **للبداية:** `tiny-voca-ar` للكلام و`whisper-turbo` للتفريغ.
- **صوت بأسلوب معين** (أخبار أو قصص): `tiny-voca-ar-v2`.
- **لهجة سعودية:** `tiny-voca-saudi`.
- **لهجة مصرية أو عراقية أو مغربية أو جزائرية:** `habibi-egy` أو `habibi-irq` أو `habibi-mar` أو `habibi-alg`، أو `lahgtna` للهجات كثيرة.
- **عربية مع كلمات إنجليزية:** `tiny-voca-ar-en`.
- **تسجيلات باللهجات العامية:** `whisper-dialectal`.
- **أعلى دقة** مع ذاكرة 8 GB أو أكثر: `qwen3-asr` أو `cohere-ar`.
- **جهاز قديم:** `whisper-small`.

التفاصيل الكاملة بالإنجليزية في [دليل النماذج](../reference/models.md).

</div>
