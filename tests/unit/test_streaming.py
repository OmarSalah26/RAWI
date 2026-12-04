"""Streaming helpers: clause splitting, pause placement and the generic fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from rawi.engines.base import SpeechResult, TTSEngine, stream_pieces
from rawi.errors import InvalidInputError
from rawi.registry.manifest import ModelSpec
from rawi.text import arabic

LONG = "ذهبنا إلى السوق في الصباح الباكر، واشترينا خبزا وجبنا، ثم عدنا إلى البيت."


def test_split_clauses_short_sentence_stays_whole() -> None:
    assert arabic.split_clauses("مرحبا، كيف حالك؟") == ["مرحبا، كيف حالك؟"]
    assert arabic.split_clauses("   ") == []


def test_split_clauses_cuts_long_sentence_at_commas() -> None:
    assert len(LONG) > arabic.CLAUSE_SPLIT_CHARS
    parts = arabic.split_clauses(LONG)
    assert parts == [
        "ذهبنا إلى السوق في الصباح الباكر،",
        "واشترينا خبزا وجبنا،",
        "ثم عدنا إلى البيت.",
    ]


def test_split_clauses_without_commas_stays_whole() -> None:
    text = "كلمة " * 20
    assert arabic.split_clauses(text) == [text.strip()]


def _render(n: int = 10) -> Any:
    def render(piece: str) -> npt.NDArray[np.float32]:
        return np.ones(n, dtype=np.float32)

    return render


def test_pauses_go_between_pieces_never_at_the_end() -> None:
    sentences = ["أهلا.", LONG]
    chunks = list(stream_pieces(sentences, _render(), 1000, [], sentence_pause_s=0.1))
    # one sentence + three clauses, each its own chunk
    assert len(chunks) == 4
    assert len(chunks[0].audio) == 10  # nothing in front of the first piece
    assert len(chunks[1].audio) == 100 + 10  # sentence pause in front of the next piece
    assert len(chunks[2].audio) == 50 + 10  # clause pause (half) in front of a clause
    assert len(chunks[3].audio) == 50 + 10
    assert all(c.audio[-1] == 1.0 for c in chunks)  # no trailing silence


def test_split_clauses_off_keeps_whole_sentences() -> None:
    chunks = list(stream_pieces([LONG], _render(), 1000, [], split_clauses=False))
    assert len(chunks) == 1


def test_silent_pieces_add_no_pause_and_report_produced() -> None:
    def render(piece: str) -> npt.NDArray[np.float32]:
        return np.zeros(0, np.float32) if "صامت" in piece else np.ones(10, np.float32)

    gen = stream_pieces(["أ.", "صامت.", "ب."], render, 1000, [], sentence_pause_s=0.1)
    chunks: list[SpeechResult] = []
    while True:
        try:
            chunks.append(next(gen))
        except StopIteration as stop:
            produced = stop.value
            break
    assert produced is True
    assert [len(c.audio) for c in chunks] == [10, 100 + 10]

    gen = stream_pieces(["صامت."], render, 1000, [])
    with pytest.raises(StopIteration) as info:
        next(gen)
    assert info.value.value is False


def test_each_chunk_carries_only_new_warnings() -> None:
    warnings: list[str] = []

    def render(piece: str) -> npt.NDArray[np.float32]:
        warnings.append(f"w:{piece}")
        return np.ones(5, np.float32)

    chunks = list(stream_pieces(["أ.", "ب."], render, 1000, warnings))
    assert [c.warnings for c in chunks] == [["w:أ."], ["w:ب."]]


class WholeTextEngine(TTSEngine):
    """An engine with no streaming of its own: only synthesize()."""

    sample_rate = 8000

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.calls: list[str] = []

    def load(self) -> None:
        self.loaded = True

    def unload(self) -> None:
        self.loaded = False

    def synthesize(
        self, text: str, voice: str | None = None, speed: float = 1.0, **opts: Any
    ) -> SpeechResult:
        assert "split_clauses" not in opts
        self.calls.append(text)
        audio = np.zeros(0, np.float32) if "صامت" in text else np.ones(80, np.float32)
        return SpeechResult(audio, self.sample_rate, ["same warning"])


def _whole(tmp_path: Path) -> WholeTextEngine:
    spec = ModelSpec(name="whole", task="tts", engine="whole", repo="me/whole")
    return WholeTextEngine(spec, tmp_path)


def test_fallback_streams_engines_without_streaming(tmp_path: Path) -> None:
    e = _whole(tmp_path)
    chunks = list(e.synthesize_stream(f"أهلا بكم. {LONG}"))
    assert e.calls[0] == "أهلا بكم."
    assert len(e.calls) == 4 and len(chunks) == 4
    assert all(c.sample_rate == 8000 for c in chunks)
    assert len(chunks[1].audio) == round(0.12 * 8000) + 80
    assert chunks[-1].audio[-1] == 1.0
    assert chunks[0].warnings == ["same warning"]  # reported once, not per piece
    assert all(not c.warnings for c in chunks[1:])


def test_fallback_can_keep_whole_sentences(tmp_path: Path) -> None:
    e = _whole(tmp_path)
    chunks = list(e.synthesize_stream(LONG, split_clauses=False))
    assert len(chunks) == 1 and e.calls == [LONG]


def test_fallback_raises_when_nothing_is_produced(tmp_path: Path) -> None:
    with pytest.raises(InvalidInputError):
        list(_whole(tmp_path).synthesize_stream("صامت."))
