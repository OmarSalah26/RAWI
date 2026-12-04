"""SpeechBrain CTC models (extra ``rawi[speechbrain]``): wav2vec2/HuBERT encoder + DNN + CTC.

Two of the leaderboard models are SpeechBrain ``EncoderASR`` checkpoints. Their
``hyperparams.yaml`` point the encoder at a Hugging Face repo (which would download a second
copy of the weights) and one still names a class removed in SpeechBrain 1.0. Rawi writes a
patched copy, ``hyperparams_rawi.yaml``, that builds the encoder from the files already pulled,
so loading works offline.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from rawi.engines.stt.torch_base import TorchSTTEngine

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

PATCHED = "hyperparams_rawi.yaml"
OLD_CLASSES = {
    "speechbrain.lobes.models.huggingface_wav2vec.HuggingFaceWav2Vec2": (
        "speechbrain.integrations.huggingface.wav2vec2.Wav2Vec2"
    ),
    "speechbrain.lobes.models.huggingface_transformers.wav2vec2.Wav2Vec2": (
        "speechbrain.integrations.huggingface.wav2vec2.Wav2Vec2"
    ),
}


def patch_hyperparams(text: str, encoder_dir: Path, save_dir: Path) -> str:
    """Point the encoder at local files and replace class paths removed in SpeechBrain 1.0."""
    for old, new in OLD_CLASSES.items():
        text = text.replace(old, new)
    text = re.sub(r"(?m)^(\s+source:).*$", lambda m: f"{m.group(1)} {encoder_dir}", text)
    return re.sub(r"(?m)^(\s+save_path:).*$", lambda m: f"{m.group(1)} {save_dir}", text)


class SpeechBrainEngine(TorchSTTEngine):
    EXTRA: ClassVar[str] = "speechbrain"
    MAX_PIECE_S: ClassVar[float] = 20.0
    USE_MPS: ClassVar[bool] = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._asr: Any = None

    def required_files(self) -> list[Path]:
        return [self.model_dir / n for n in ("hyperparams.yaml", "config.json", "wav2vec2.ckpt")]

    def _prepare(self) -> Path:
        """Folder with only the encoder's config and checkpoint: SpeechBrain takes the first
        ``.ckpt`` it finds in its source folder as the encoder, so the others must not be there.
        """
        enc = self.model_dir / "rawi_encoder"
        enc.mkdir(exist_ok=True)
        for name in ("config.json", "preprocessor_config.json", "wav2vec2.ckpt"):
            src, dst = self.model_dir / name, enc / name
            if src.exists() and not dst.exists():
                dst.symlink_to(src)
        text = (self.model_dir / "hyperparams.yaml").read_text(encoding="utf-8")
        save = self.model_dir / "rawi_sb"
        (self.model_dir / PATCHED).write_text(patch_hyperparams(text, enc, save), encoding="utf-8")
        return enc

    def _load_model(self, device: str) -> None:
        from speechbrain.inference.ASR import EncoderASR

        self._prepare()
        self._asr = EncoderASR.from_hparams(
            source=str(self.model_dir),
            hparams_file=PATCHED,
            savedir=str(self.model_dir / "rawi_sb"),
            run_opts={"device": device},
        )
        self._asr.mods.eval()

    def _unload_model(self) -> None:
        self._asr = None

    def _transcribe_piece(
        self, audio: npt.NDArray[np.float32], language: str | None, opts: dict[str, Any]
    ) -> tuple[str, str | None]:
        import torch

        wavs = torch.from_numpy(audio).unsqueeze(0).to(self.active_device)
        lens = torch.tensor([1.0], device=self.active_device)
        with torch.inference_mode():
            words, _ = self._asr.transcribe_batch(wavs, lens)
        text = words[0]
        return (" ".join(text) if isinstance(text, list) else str(text)), None
