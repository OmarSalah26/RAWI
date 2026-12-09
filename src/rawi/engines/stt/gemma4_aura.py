"""EgyTalk-AURA-v1 (NAMAA) through transformers + torch (optional extra ``rawi[aura]``).

EgyTalk-AURA is a Gemma 4 E4B-it fine-tune (8B parameters) that turns up to 30 s of Egyptian
Arabic speech into one JSON object: a verbatim transcript (with ``Speaker N:`` turn labels when
several people speak) plus an ``audio_analysis`` block (speaker count, per-speaker gender, age
group, speaking rate and emotion, overlapping speech, background noise, code-switching).

Rawi returns the transcript as the text and keeps each piece's ``audio_analysis`` in
``TranscriptResult.analysis`` (shown in ``verbose_json`` and ``rawi run --format json``).

The model adds a learned fusion of the audio encoder's layers, defined in the repository's own
``modeling_gemma4_audio_fusion.py``; it loads with ``trust_remote_code=True``. Rawi pins the
repository to one reviewed commit and loads it from the local model folder, so only that copy
of the code runs. The file re-implements the audio encoder from transformers 5.17, so the extra
pins ``transformers==5.17.*`` and the engine refuses other versions.

The prompt is the model's training prompt (``prompt.txt``), placed before the audio as in
training; decoding is greedy, up to 1,024 new tokens. Audio is split into pieces of at most
30 s (the model's limit). Speaker numbers restart in every piece.

Memory: the weights are bfloat16, about 16 GB; on CPU they stay bfloat16 (``cpu_dtype``).
"""

from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING, Any, ClassVar

from rawi.engines.base import TranscriptResult
from rawi.engines.stt.torch_base import SAMPLE_RATE, TorchSTTEngine
from rawi.errors import MissingExtraError

if TYPE_CHECKING:
    from pathlib import Path

    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.aura")
EXTRA = "aura"
#: transformers minor version the model's remote code was written against.
TRANSFORMERS_SERIES = (5, 17)
MAX_NEW_TOKENS = 1024
REMOTE_CODE = "modeling_gemma4_audio_fusion.py"
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def transformers_matches(series: tuple[int, int] = TRANSFORMERS_SERIES) -> bool:
    """True when the installed transformers is the release series the remote code targets."""
    from importlib.metadata import PackageNotFoundError, version

    try:
        parts = version("transformers").split(".")
        return (int(parts[0]), int(parts[1])) == series
    except (PackageNotFoundError, ValueError, IndexError):
        return False


def parse_answer(raw: str) -> tuple[str, dict[str, Any] | None]:
    """Split the model's JSON answer into ``(transcript, audio_analysis)``.

    The answer should be plain JSON; Markdown fences or text around the object are tolerated.
    If no JSON object can be read, the whole answer is treated as the transcript.
    """
    text = _FENCE.sub("", raw.strip())
    start, end = text.find("{"), text.rfind("}")
    data: Any = None
    if start != -1 and end > start:
        try:
            data = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            data = None
    if not isinstance(data, dict):
        log.warning("EgyTalk-AURA answer is not valid JSON; using it as plain text")
        return text, None
    transcription = data.get("transcription")
    if isinstance(transcription, dict):
        transcript = str(transcription.get("text") or "")
    else:
        transcript = str(transcription or "")
    analysis = data.get("audio_analysis")
    return transcript.strip(), analysis if isinstance(analysis, dict) else None


class EgyTalkAuraEngine(TorchSTTEngine):
    EXTRA: ClassVar[str] = EXTRA
    MAX_PIECE_S: ClassVar[float] = 30.0

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._model: Any = None
        self._processor: Any = None
        self._prompt = ""
        self._analyses: list[dict[str, Any]] = []

    def required_files(self) -> list[Path]:
        return [
            self.model_dir / name
            for name in ("config.json", "prompt.txt", REMOTE_CODE, "model.safetensors")
        ]

    def load(self) -> None:
        if not self.loaded and self.EXTRA and not transformers_matches():
            from importlib.metadata import PackageNotFoundError, version

            try:
                found = version("transformers")
            except PackageNotFoundError:
                found = "none"
            log.error(
                "%s needs transformers %d.%d.x (found %s)",
                self.spec.name,
                *TRANSFORMERS_SERIES,
                found,
            )
            raise MissingExtraError(self.spec.name, EXTRA)
        super().load()

    def _load_model(self, device: str) -> None:
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self._prompt = (self.model_dir / "prompt.txt").read_text(encoding="utf-8").strip()
        self._processor = AutoProcessor.from_pretrained(str(self.model_dir))
        self._model = AutoModelForMultimodalLM.from_pretrained(
            str(self.model_dir),
            dtype=self.torch_dtype(device),
            device_map=device,
            trust_remote_code=True,
        ).eval()

    def _unload_model(self) -> None:
        self._model = None
        self._processor = None

    def _generate(self, audio: npt.NDArray[np.float32], max_new_tokens: int) -> str:
        import torch

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self._prompt},
                    {"type": "audio", "audio": audio},
                ],
            }
        ]
        inputs = self._processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
            sampling_rate=SAMPLE_RATE,
        ).to(self._model.device)
        with torch.inference_mode():
            out = self._model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        prompt_len = inputs["input_ids"].shape[1]
        return str(self._processor.decode(out[0, prompt_len:], skip_special_tokens=True))

    def _smoke_test(self) -> None:
        import numpy as np

        rng = np.random.default_rng(0)
        self._generate((0.01 * rng.standard_normal(SAMPLE_RATE)).astype(np.float32), 4)

    def _transcribe_piece(
        self, audio: npt.NDArray[np.float32], language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        text, analysis = parse_answer(self._generate(audio, MAX_NEW_TOKENS))
        if analysis is not None:
            self._analyses.append(analysis)
        return text, None

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult:
        self._analyses = []
        result = super().transcribe(audio, sample_rate, language, **opts)
        result.analysis = list(self._analyses) or None
        return result
