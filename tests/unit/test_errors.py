from __future__ import annotations

from rawi.errors import (
    FfmpegRequiredError,
    GatedModelError,
    MissingExtraError,
    ModelNotFoundError,
    ModelNotPulledError,
    RawiError,
)


def test_openai_error_shape() -> None:
    body = ModelNotPulledError("tiny-voca-ar").to_openai()
    assert set(body) == {"error"}
    assert set(body["error"]) == {"message", "type", "code"}
    assert body["error"]["code"] == "model_not_pulled"
    assert "rawi pull tiny-voca-ar" in body["error"]["message"]


def test_every_error_has_a_fix_command() -> None:
    errors: list[RawiError] = [
        ModelNotFoundError("tiny", ["tiny-voca-ar"]),
        ModelNotPulledError("tiny-voca-ar"),
        MissingExtraError("cohere-ar", "cohere"),
        GatedModelError("cohere-ar", "CohereLabs/cohere-transcribe-arabic-07-2026"),
        FfmpegRequiredError("mp3"),
    ]
    for err in errors:
        assert err.fix, type(err).__name__
        assert "Fix:" in err.user_message()


def test_statuses() -> None:
    assert ModelNotFoundError("x").http_status == 404
    assert MissingExtraError("x", "cohere").http_status == 400
    assert GatedModelError("x", "o/r").http_status == 401
    assert FfmpegRequiredError("mp3").http_status == 415


def test_suggestions_in_message() -> None:
    err = ModelNotFoundError("tiny-voca", ["tiny-voca-ar"])
    assert "Did you mean: tiny-voca-ar?" in err.message
    fix = MissingExtraError("cohere-ar", "cohere").fix or ""
    assert 'pip install "rawi-speech[cohere]"' in fix
