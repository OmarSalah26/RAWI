from __future__ import annotations

from rawi.text import arabic


def test_normalize() -> None:
    assert arabic.normalize("  مرحـــبا   بكم  ") == "مرحبا بكم"
    assert arabic.normalize("عام ٢٠٢٦ و ۱۲") == "عام 2026 و 12"
    assert arabic.normalize("سطر  أول\n\n  سطر ثان ") == "سطر أول\nسطر ثان"
    # NFC: alef + hamza above (decomposed) becomes the precomposed letter
    assert arabic.normalize("أ") == "أ"


def test_split_sentences_keeps_punctuation() -> None:
    text = "مرحبا بكم. كيف حالكم؟ أنا بخير!\nسطر جديد"
    assert arabic.split_sentences(text) == ["مرحبا بكم.", "كيف حالكم؟", "أنا بخير!", "سطر جديد"]


def test_split_sentences_does_not_split_on_commas() -> None:
    assert arabic.split_sentences("أولا، ثانيا، ثالثا.") == ["أولا، ثانيا، ثالثا."]


def test_ensure_final_punctuation() -> None:
    assert arabic.ensure_final_punctuation("مرحبا") == "مرحبا."
    assert arabic.ensure_final_punctuation("مرحبا؟") == "مرحبا؟"


def test_split_oversized() -> None:
    assert arabic.split_oversized("أولا، ثانيا؛ ثالثا") == ["أولا،", "ثانيا؛", "ثالثا"]
    assert arabic.split_oversized("واحد اثنان ثلاثة أربعة") == ["واحد اثنان", "ثلاثة أربعة"]
    assert arabic.split_oversized("كلمة") == []


def test_chunk_by_budget_splits_until_it_fits() -> None:
    sentence = " ".join(["كلمة"] * 40)  # 40 words x 4 letters

    def measure(piece: str) -> int:
        return len(piece.replace(" ", ""))

    chunks = arabic.chunk_by_budget(sentence, measure, budget=50)
    assert all(measure(c) <= 50 for c in chunks)
    assert " ".join(chunks) == sentence


def test_chunk_by_budget_skips_unpronounceable_and_reports_drops() -> None:
    assert arabic.chunk_by_budget("abc", lambda p: None, 10) == []
    dropped: list[str] = []
    assert arabic.chunk_by_budget("طويلةجدا", lambda p: 999, 10, dropped.append) == []
    assert dropped == ["طويلةجدا"]


def test_skipped_spans_and_has_arabic() -> None:
    assert arabic.skipped_spans("مرحبا hello 😀 بكم") == ["hello", "😀"]
    assert arabic.has_arabic("hello مرحبا")
    assert not arabic.has_arabic("hello 123")
