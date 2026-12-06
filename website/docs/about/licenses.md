# Licenses and credits

Rawi is licensed under the [Apache License 2.0](https://github.com/OmarSalah26/RAWI/blob/main/LICENSE).

Rawi does not distribute model weights. `rawi pull` downloads them from their original
publishers, and each model keeps its own license. Read it before you use a model's output,
especially commercially.

## Models

| Model | Publisher | License |
| --- | --- | --- |
| `tiny-voca-ar` | [oddadmix/tiny-voca-arabic](https://huggingface.co/oddadmix/tiny-voca-arabic), based on tiny-voca by Muhammed Nazeem | Apache-2.0 |
| `tiny-voca-ar-v2` | [oddadmix/tiny-voca-arabic-v2.1](https://huggingface.co/oddadmix/tiny-voca-arabic-v2.1) | Apache-2.0 |
| `tiny-voca-saudi` | [Messam174/tiny-voca-arabic-TTS-saudi](https://huggingface.co/Messam174/tiny-voca-arabic-TTS-saudi) | Apache-2.0 |
| `supertonic-3` | [Supertone/supertonic-3](https://huggingface.co/Supertone/supertonic-3), Supertone Inc. | OpenRAIL-M |
| `whisper-turbo` | [deepdml/faster-whisper-large-v3-turbo-ct2](https://huggingface.co/deepdml/faster-whisper-large-v3-turbo-ct2), from OpenAI Whisper | MIT |
| `whisper-small`, `whisper-medium`, `whisper-large-v3` | [Systran](https://huggingface.co/Systran) faster-whisper conversions of OpenAI Whisper | MIT |
| `whisper-dialectal` | [oddadmix/whisper-large-v3-arabic-dialectal-v2](https://huggingface.co/oddadmix/whisper-large-v3-arabic-dialectal-v2), CT2 conversion by SohailElsek | Apache-2.0 |
| `qwen3-asr` | [Qwen/Qwen3-ASR-1.7B-hf](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf), Alibaba Qwen team | Apache-2.0 |
| `tiny-voca-ar-en` | [oddadmix/tiny-voca-arabic-code-switching](https://huggingface.co/oddadmix/tiny-voca-arabic-code-switching) | Apache-2.0 |
| `nabra` | [oddadmix/Nabra-82M-v0.1](https://huggingface.co/oddadmix/Nabra-82M-v0.1) | Apache-2.0 |
| `silma-tts` | [silma-ai/silma-tts](https://huggingface.co/silma-ai/silma-tts), SILMA AI | Apache-2.0 |
| `habibi-msa`, `-egy`, `-irq`, `-mar`, `-alg` | [SWivid/Habibi-TTS](https://huggingface.co/SWivid/Habibi-TTS) | Apache-2.0 |
| `habibi`, `habibi-sau`, `habibi-uae` | [SWivid/Habibi-TTS](https://huggingface.co/SWivid/Habibi-TTS) (Unified and Specialized) | CC-BY-NC-SA-4.0, non-commercial |
| `arabic-f5` | [IbrahimSalah/Arabic-F5-TTS-v2](https://huggingface.co/IbrahimSalah/Arabic-F5-TTS-v2) | Fair Noncommercial Research |
| `xtts-v2` | [coqui/XTTS-v2](https://huggingface.co/coqui/XTTS-v2), Coqui | CPML, non-commercial |
| `fasih` | [NightPrince/Fasih-TTS-V1](https://huggingface.co/NightPrince/Fasih-TTS-V1) | CPML, non-commercial |
| `speecht5-ar` | [MBZUAI/speecht5_tts_clartts_ar](https://huggingface.co/MBZUAI/speecht5_tts_clartts_ar) | CC-BY-NC-4.0 |
| `omnivoice` | [k2-fsa/OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | CC-BY-NC-4.0 (code Apache-2.0) |
| `voxtral-tts` | [mlx-community/Voxtral-4B-TTS-2603-mlx-4bit](https://huggingface.co/mlx-community/Voxtral-4B-TTS-2603-mlx-4bit), from Mistral AI | CC-BY-NC-4.0 |
| `higgs-tts-3` | [bosonai/higgs-tts-3-4b](https://huggingface.co/bosonai/higgs-tts-3-4b), Boson AI | Boson research, non-commercial |
| `fish-s2-pro` | [mlx-community/fish-audio-s2-pro-bf16](https://huggingface.co/mlx-community/fish-audio-s2-pro-bf16), from Fish Audio | Fish Audio research |
| `chatterbox-ar` | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox), Resemble AI | MIT |
| `lahgtna`, `lahgtna-v0` | [oddadmix/lahgtna-chatterbox-v1](https://huggingface.co/oddadmix/lahgtna-chatterbox-v1), [v0](https://huggingface.co/oddadmix/lahgtna-chatterbox-v0) | MIT |
| `voxcpm2` | [openbmb/VoxCPM2](https://huggingface.co/openbmb/VoxCPM2), OpenBMB | Apache-2.0 |
| `qwencleo-asr` | [mohammedaly22/QwenCleo-ASR](https://huggingface.co/mohammedaly22/QwenCleo-ASR), fine-tuned from Qwen3-ASR-1.7B; loaded with [qwen-asr](https://pypi.org/project/qwen-asr/) (Apache-2.0) | Apache-2.0 |
| `egytalk-asr` | [NAMAA-Space/EgypTalk-ASR-v2](https://huggingface.co/NAMAA-Space/EgypTalk-ASR-v2), fine-tuned from NVIDIA's Arabic FastConformer; loaded with NVIDIA NeMo (Apache-2.0) | CC-BY-4.0 (attribution) |
| `sirocco-asr` | [AI71ai/Sirocco-ASR-v1](https://huggingface.co/AI71ai/Sirocco-ASR-v1), AI71, fine-tuned from Cohere Transcribe Arabic | **CC-BY-NC-4.0** (non-commercial) |
| `cohere-ar` | [CohereLabs/cohere-transcribe-arabic-07-2026](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026) | Apache-2.0 (gated) |

## Bundled third-party code

These components are vendored in `src/rawi/vendor/` with their licenses. Sources and commits are
listed in [`vendor/README.md`](https://github.com/OmarSalah26/RAWI/blob/main/src/rawi/vendor/README.md)
and [`NOTICE`](https://github.com/OmarSalah26/RAWI/blob/main/NOTICE).

| Component | Source | License |
| --- | --- | --- |
| tiny-voca-arabic front end (normalization, numbers, phonemes) | oddadmix/tiny-voca-arabic Space | Apache-2.0 |
| CATT Arabic diacritizer | [abjadai/catt](https://github.com/abjadai/catt) (catt-tashkeel 1.0.2), Faris Alasmary / Abjad AI | Apache-2.0 |
| tiny-voca code-switching front end | oddadmix/tiny-voca-arabic-code-switching | Apache-2.0 |
| dizione English phonemizer | vendored with the code-switching front end (see `vendor/README.md`) | Apache-2.0 |
| Supertonic text front end | [supertone-inc/supertonic](https://github.com/supertone-inc/supertonic) | MIT |

## Main dependencies

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (MIT),
[ONNX Runtime](https://onnxruntime.ai) (MIT), [FastAPI](https://fastapi.tiangolo.com) (MIT),
[Typer](https://typer.tiangolo.com) (MIT), [Hugging Face Hub](https://github.com/huggingface/huggingface_hub)
(Apache-2.0), and, with the optional extras, [PyTorch](https://pytorch.org) (BSD-3-Clause),
[Transformers](https://github.com/huggingface/transformers) (Apache-2.0),
[chatterbox-tts](https://github.com/resemble-ai/chatterbox) (MIT), [VoxCPM](https://github.com/OpenBMB/VoxCPM) (Apache-2.0),
[F5-TTS](https://github.com/SWivid/F5-TTS) (MIT), [Kokoro](https://github.com/hexgrad/kokoro) (Apache-2.0) and
espeak-ng with phonemizer-fork (GPL-3.0, `kokoro` extra only).

Thanks to everyone who published these models and tools openly.
