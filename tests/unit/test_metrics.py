from __future__ import annotations

from rawi.text.metrics import cer, normalize_arabic


def test_normalize_arabic() -> None:
    assert normalize_arabic("مَرْحَبًا بِكُمْ، في رَاوِي!") == "مرحبا بكم في راوي"
    assert normalize_arabic("إلى مدرسة أحمد") == "الي مدرسه احمد"


def test_cer() -> None:
    assert cer("مرحبا بكم", "مَرْحَبًا بِكُمْ") == 0.0
    assert cer("مرحبا", "مرحب") == 0.2
    assert cer("", "") == 0.0
    assert cer("", "x") == 1.0
