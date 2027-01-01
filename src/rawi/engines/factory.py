"""Engine name → class, imported lazily so torch etc. load only when needed."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

from rawi.engines.base import Engine
from rawi.errors import EngineUnavailableError
from rawi.registry.manifest import ModelSpec

ENGINES: dict[str, str] = {
    "tiny_voca_onnx": "rawi.engines.tts.tiny_voca:TinyVocaEngine",
    "tiny_voca_cs_onnx": "rawi.engines.tts.tiny_voca_cs:TinyVocaCodeSwitchEngine",
    "supertonic_onnx": "rawi.engines.tts.supertonic:SupertonicEngine",
    "chatterbox": "rawi.engines.tts.chatterbox:ChatterboxEngine",
    "voxcpm": "rawi.engines.tts.voxcpm:VoxCPMEngine",
    "masry_speech": "rawi.engines.tts.masry_speech:MasrySpeechEngine",
    "f5_tts": "rawi.engines.tts.f5:F5Engine",
    "kokoro": "rawi.engines.tts.kokoro_engine:KokoroEngine",
    "xtts": "rawi.engines.tts.xtts:XTTSEngine",
    "speecht5": "rawi.engines.tts.speecht5:SpeechT5Engine",
    "omnivoice": "rawi.engines.tts.omnivoice_engine:OmniVoiceEngine",
    "mlx_audio": "rawi.engines.tts.mlx_audio_engine:MLXAudioEngine",
    "faster_whisper": "rawi.engines.stt.faster_whisper:FasterWhisperEngine",
    "cohere_asr": "rawi.engines.stt.cohere:CohereAsrEngine",
    "qwen3_asr": "rawi.engines.stt.qwen3:Qwen3AsrEngine",
    "sirocco_asr": "rawi.engines.stt.sirocco:SiroccoAsrEngine",
    "qwen_asr_pkg": "rawi.engines.stt.qwen_asr_pkg:QwenAsrPackageEngine",
    "nemo_asr": "rawi.engines.stt.nemo_asr:NemoAsrEngine",
    "tiny_voca_neural_onnx": "rawi.engines.tts.tiny_voca_neural:TinyVocaNeuralEngine",
    "cohere2_asr": "rawi.engines.stt.cohere2:Cohere2AsrEngine",
    "gemma4_aura": "rawi.engines.stt.gemma4_aura:EgyTalkAuraEngine",
    "tinyasr": "rawi.engines.stt.tinyasr:TinyAsrEngine",
}


def engine_class(name: str) -> type[Engine]:
    target = ENGINES.get(name)
    if target is None:
        raise EngineUnavailableError(
            name, f"no engine named '{name}' (known: {', '.join(ENGINES)})"
        )
    module_name, _, attr = target.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name == module_name:
            raise EngineUnavailableError(name, "it is not implemented in this version yet") from exc
        raise
    cls: type[Engine] = getattr(module, attr)
    return cls


def create_engine(spec: ModelSpec, model_dir: Path, device: str = "auto", **opts: Any) -> Engine:
    return engine_class(spec.engine)(spec, model_dir, device, **opts)
