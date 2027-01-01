"""TinyASR (Telegram): a 30 MB INT4 Zipformer for Arabic and its dialects, on the CPU.

The recognizer is a Rust library with no Python package Rawi can ship. Its repository also
publishes the library as WebAssembly, which ``wasmtime`` runs in-process on macOS, Linux and
Windows: no Rust toolchain and no native library to build. ``rawi pull`` fetches that ``.wasm``
file (pinned by checksum) next to the model.

The runtime has its own voice activity detection, cuts long recordings itself with a bounded
window, writes punctuation, and gives a time for every word. Each piece it returns becomes one
segment. It recognizes one language per call: ``ar``, or a dialect code such as ``ar-EG``.
"""

from __future__ import annotations

import gzip
import json
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from rawi.audio.vad import is_silent
from rawi.engines.base import Segment, STTEngine, TranscriptResult
from rawi.errors import InvalidInputError, ModelNotPulledError

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

log = logging.getLogger("rawi.engines.tinyasr")
SAMPLE_RATE = 16000
PUSH_S = 10  # audio given to the runtime per call; it keeps only a sliding window
ERR_LEN = 512
READ_CHUNK = 4096


class TinyAsrRuntime:
    """The TinyASR C API (``include/tinyasr.h``) as exported by its WebAssembly build."""

    def __init__(self, wasm: Path) -> None:
        import wasmtime

        engine = wasmtime.Engine()
        module = wasmtime.Module.from_file(engine, str(wasm))
        self._store: Any = wasmtime.Store(engine)
        clock = wasmtime.Func(
            self._store, wasmtime.FuncType([], [wasmtime.ValType.f64()]), time.monotonic
        )
        self._exports: Any = wasmtime.Instance(self._store, module, [clock]).exports(self._store)
        self._memory: Any = self._exports["memory"]
        self._models = 0

    def call(self, name: str, *args: Any) -> Any:
        return self._exports[name](self._store, *args)

    def put(self, data: bytes) -> int:
        """Copy ``data`` into the runtime's memory; release it with ``free``."""
        ptr = int(self.call("tinyasr_alloc", len(data)))
        if not ptr:
            raise MemoryError("the TinyASR runtime is out of memory")
        self._memory.write(self._store, data, ptr)
        return ptr

    def free(self, ptr: int, size: int) -> None:
        self.call("tinyasr_dealloc", ptr, size)

    def text(self, ptr: int) -> str:
        """Read the NUL-terminated UTF-8 string at ``ptr``."""
        out = bytearray()
        end = self._memory.data_len(self._store)
        while ptr < end:
            chunk = bytes(self._memory.read(self._store, ptr, min(ptr + READ_CHUNK, end)))
            stop = chunk.find(0)
            if stop >= 0:
                out += chunk[:stop]
                break
            out += chunk
            ptr += len(chunk)
        return out.decode("utf-8")

    def _create(self, name: str, *args: Any) -> int:
        """Call a constructor whose last two arguments are an error buffer and its size."""
        err = self.put(bytes(ERR_LEN))
        try:
            ptr = int(self.call(name, *args, err, ERR_LEN))
            if not ptr:
                raise RuntimeError(f"{name}: {self.text(err) or 'unknown error'}")
            return ptr
        finally:
            self.free(err, ERR_LEN)

    def load(self, model: bytes, vad: bytes) -> None:
        a, v = self.put(model), self.put(vad)
        try:
            self._models = self._create("tinyasr_load", a, len(model), v, len(vad))
        finally:
            self.free(a, len(model))
            self.free(v, len(vad))

    def transcribe(
        self, audio: npt.NDArray[np.float32], language: str, beam: int = 0, context: str = ""
    ) -> list[list[dict[str, Any]]]:
        """Recognize 16 kHz mono audio. Returns the pieces, each a list of
        ``{"text", "start", "end", "join"?}`` words."""
        lang = language.encode() + b"\0"
        lang_ptr = self.put(lang)
        try:
            file = self._create("tinyasr_file_new", self._models, lang_ptr, beam)
        finally:
            self.free(lang_ptr, len(lang))
        pieces: list[list[dict[str, Any]]] = []

        def drain() -> None:
            while ptr := int(self.call("tinyasr_file_next", file)):
                pieces.append(json.loads(self.text(ptr)))

        if context:
            raw = context.replace("\0", " ").encode() + b"\0"
            ctx = self.put(raw)
            self.call("tinyasr_file_set_context", file, ctx, 0, 0, 0.0)
            self.free(ctx, len(raw))
        step = PUSH_S * SAMPLE_RATE
        for start in range(0, len(audio), step):
            data = audio[start : start + step].astype("<f4").tobytes()
            ptr = self.put(data)
            self.call("tinyasr_file_push", file, ptr, len(data) // 4)
            self.free(ptr, len(data))
            drain()
        self.call("tinyasr_file_finish", file)
        drain()
        self.call("tinyasr_file_free", file)
        return pieces


def join_words(words: list[dict[str, Any]]) -> str:
    """Words to text; a word marked ``join`` attaches to the previous one without a space."""
    return "".join(("" if w.get("join") else " ") + str(w["text"]) for w in words).strip()


def _read(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()


class TinyAsrEngine(STTEngine):
    """Manifest options: ``model``, ``vad`` and ``wasm``, paths inside the model folder.

    Per call: ``beam_size`` (default 4; 1 is fastest) and ``prompt`` (names or terms to favour).
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._runtime: TinyAsrRuntime | None = None

    def _files(self) -> tuple[Path, Path, Path]:
        o = self.spec.options
        return (
            self.model_dir / str(o.get("wasm", "runtime/tinyasr-relaxed.wasm")),
            self.model_dir / str(o.get("model", "models/ar.tzf.gz")),
            self.model_dir / str(o.get("vad", "models/silero_vad.onnx.gz")),
        )

    def load(self) -> None:
        if self.loaded:
            return
        wasm, model, vad = self._files()
        missing = [p for p in (wasm, model, vad) if not p.is_file()]
        if missing:
            log.error("missing model files: %s", ", ".join(map(str, missing)))
            raise ModelNotPulledError(self.spec.name)
        runtime = TinyAsrRuntime(wasm)
        runtime.load(_read(model), _read(vad))
        self._runtime = runtime
        self.loaded = True
        log.info("loaded %s on cpu (WebAssembly)", self.spec.name)

    def unload(self) -> None:
        self._runtime = None  # the runtime's memory goes with it
        self.loaded = False

    def check_language(self, language: str | None) -> str:
        """The model's own spelling of ``language``; no language or ``auto`` means Arabic."""
        if language in (None, "", "auto"):
            return self.spec.languages[0]
        for code in self.spec.languages:
            if code.lower() == str(language).replace("_", "-").lower():
                return code
        raise InvalidInputError(
            f"{self.spec.name} does not support language '{language}'.",
            fix=f"Pass --language with one of: {', '.join(self.spec.languages)}",
        )

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
        language: str | None = "ar",
        **opts: Any,
    ) -> TranscriptResult:
        from rawi.audio.io import resample

        lang = self.check_language(language)
        if not self.loaded:
            self.load()
        assert self._runtime is not None
        audio = resample(audio, sample_rate, SAMPLE_RATE)
        duration = len(audio) / SAMPLE_RATE
        if is_silent(audio):
            return TranscriptResult("", lang, duration, [])
        try:
            pieces = self._runtime.transcribe(
                audio,
                lang,
                beam=int(opts.get("beam_size") or 0),
                context=str(opts.get("prompt") or ""),
            )
        except Exception:
            self.unload()  # a trap leaves the runtime's memory undefined; start fresh next time
            raise
        segments = [
            Segment(float(p[0]["start"]), float(p[-1]["end"]), join_words(p)) for p in pieces if p
        ]
        return TranscriptResult(" ".join(s.text for s in segments), lang, duration, segments)
