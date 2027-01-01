"""Model manifest: the built-in ``models.yaml`` plus the user's ``models.local.yaml``."""

from __future__ import annotations

import difflib
from importlib import resources
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from rawi.errors import ManifestError, ModelNotFoundError

Task = Literal["tts", "stt"]

#: Python modules that must be importable for each optional extra.
EXTRA_MODULES: dict[str, tuple[str, ...]] = {
    "cohere": ("torch", "transformers", "librosa", "sentencepiece"),
    "qwen": ("torch", "transformers"),
    "sirocco": ("torch", "transformers", "julius", "librosa"),
    "chatterbox": ("torch", "chatterbox", "safetensors"),
    "voxcpm": ("torch", "voxcpm"),
    "f5": ("torch", "f5_tts", "vocos"),
    "kokoro": ("torch", "kokoro", "misaki", "phonemizer", "espeakng_loader"),
    "xtts": ("torch", "TTS"),
    "speecht5": ("torch", "transformers", "sentencepiece", "pyarrow"),
    "omnivoice": ("torch", "omnivoice"),
    "mlx": ("mlx", "mlx_audio"),
    "qwencleo": ("torch", "qwen_asr"),
    "nemo": ("torch", "nemo"),
    "aura": ("torch", "transformers", "accelerate", "PIL"),
}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Voice(_Strict):
    id: str
    name: str


class Asset(_Strict):
    """A file fetched from a plain URL (for weights not hosted on Hugging Face)."""

    url: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    dest: str
    unpack: Literal["zip"] | None = None
    size_mb: int | None = None

    @field_validator("dest")
    @classmethod
    def _relative_dest(cls, v: str) -> str:
        p = Path(v)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("dest must be a relative path inside the model folder")
        return v


class ModelSpec(_Strict):
    name: str = Field(pattern=r"^[a-z0-9][a-z0-9._-]*$")
    task: Task
    engine: str
    repo: str = Field(pattern=r"^[\w.-]+/[\w.-]+$")
    revision: str = "main"
    files: list[str] | None = None  # allow_patterns for snapshot_download; None = whole repo
    assets: list[Asset] = []
    dialects: list[str] = []
    languages: list[str] = []
    voices: list[Voice] = []
    sample_rate: int | None = None
    size_mb: int | None = None
    license: str | None = None
    gated: bool = False
    requires_extra: str | None = None
    # Default per-call engine options (e.g. tiny-voca's case_endings: false for dialect voices).
    options: dict[str, str | int | float | bool] = {}
    # For adapters (LoRA): the built-in model they sit on. `rawi pull` fetches it too, into its own
    # folder, so it is shared with that model instead of downloaded twice.
    base_model: str | None = None
    description_ar: str | None = None
    description_en: str | None = None

    @property
    def default_voice(self) -> str | None:
        return self.voices[0].id if self.voices else None


class Manifest(_Strict):
    default_tts: str | None = None
    default_stt: str | None = None
    models: list[ModelSpec] = []


class ModelRef(_Strict):
    """``name`` or ``name:revision``."""

    name: str
    revision: str | None = None

    @classmethod
    def parse(cls, ref: str) -> ModelRef:
        name, sep, rev = ref.strip().partition(":")
        if not name or (sep and not rev):
            raise ModelNotFoundError(ref)
        return cls(name=name, revision=rev or None)


def _read_yaml(text: str, source: str) -> Manifest:
    try:
        data: Any = yaml.safe_load(text) or {}
        return Manifest.model_validate(data)
    except (yaml.YAMLError, ValidationError) as exc:
        raise ManifestError(source, str(exc)) from exc


def builtin_manifest() -> Manifest:
    text = resources.files("rawi.registry").joinpath("models.yaml").read_text(encoding="utf-8")
    return _read_yaml(text, "built-in models.yaml")


class Registry:
    """All known models: built-in entries, overridden or extended by the local file."""

    def __init__(self, manifests: list[Manifest]) -> None:
        self._models: dict[str, ModelSpec] = {}
        self.default_tts: str | None = None
        self.default_stt: str | None = None
        for m in manifests:  # later manifests win
            for spec in m.models:
                self._models[spec.name] = spec
            self.default_tts = m.default_tts or self.default_tts
            self.default_stt = m.default_stt or self.default_stt

    @classmethod
    def load(cls, local_path: Path | None = None) -> Registry:
        manifests = [builtin_manifest()]
        if local_path is not None and local_path.is_file():
            manifests.append(_read_yaml(local_path.read_text(encoding="utf-8"), str(local_path)))
        return cls(manifests)

    def all(self) -> list[ModelSpec]:
        return list(self._models.values())

    def names(self) -> list[str]:
        return list(self._models)

    def get(self, ref: str | ModelRef) -> ModelSpec:
        """Resolve a reference; a ``:revision`` suffix overrides the manifest revision."""
        r = ModelRef.parse(ref) if isinstance(ref, str) else ref
        spec = self._models.get(r.name)
        if spec is None:
            close = difflib.get_close_matches(r.name, self.names(), n=3, cutoff=0.5)
            raise ModelNotFoundError(r.name, close)
        if r.revision:
            spec = spec.model_copy(update={"revision": r.revision})
        return spec
