"""Typed errors shared by the CLI and the HTTP API.

Every error says what went wrong and, where possible, the exact command that fixes it.
The API renders them in OpenAI's shape: ``{"error": {"message", "type", "code"}}``.
"""

from __future__ import annotations

from typing import Any, ClassVar


class RawiError(Exception):
    """Base class. Subclasses set the HTTP status and OpenAI error type/code."""

    http_status: ClassVar[int] = 500
    error_type: ClassVar[str] = "server_error"
    code: ClassVar[str] = "internal_error"

    def __init__(self, message: str, fix: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.fix = fix

    def user_message(self) -> str:
        """Message plus the fix command, for CLI output and API responses."""
        if self.fix:
            return f"{self.message}\nFix: {self.fix}"
        return self.message

    def to_openai(self) -> dict[str, Any]:
        return {
            "error": {"message": self.user_message(), "type": self.error_type, "code": self.code}
        }


class ModelNotFoundError(RawiError):
    """The name is not in any manifest."""

    http_status = 404
    error_type = "invalid_request_error"
    code = "model_not_found"

    def __init__(self, name: str, suggestions: list[str] | None = None) -> None:
        hint = f" Did you mean: {', '.join(suggestions)}?" if suggestions else ""
        super().__init__(
            f"Unknown model '{name}'.{hint}",
            fix="rawi models",
        )
        self.name = name
        self.suggestions = suggestions or []


class ModelNotPulledError(RawiError):
    """The model is known but not downloaded yet."""

    http_status = 404
    error_type = "invalid_request_error"
    code = "model_not_pulled"

    def __init__(self, name: str) -> None:
        super().__init__(f"Model '{name}' is not downloaded.", fix=f"rawi pull {name}")
        self.name = name


class MissingExtraError(RawiError):
    """An optional dependency group is required for this model."""

    http_status = 400
    error_type = "invalid_request_error"
    code = "missing_extra"

    def __init__(self, name: str, extra: str) -> None:
        super().__init__(
            f"Model '{name}' needs the optional '{extra}' dependencies, which are not installed.",
            fix=f'pip install "rawi-speech[{extra}]"',
        )
        self.name = name
        self.extra = extra


class DependencyVersionError(RawiError):
    """An installed package is too old for this model."""

    http_status = 400
    error_type = "invalid_request_error"
    code = "dependency_version"

    def __init__(self, name: str, package: str, required: str, found: str) -> None:
        super().__init__(
            f"Model '{name}' needs {package}{required}, but {found} is installed.",
            fix=f'pip install --upgrade "{package}{required}"',
        )
        self.name = name


class GatedModelError(RawiError):
    """Hugging Face refused the download: terms not accepted or no token."""

    http_status = 401
    error_type = "authentication_error"
    code = "gated_model"

    def __init__(self, name: str, repo: str) -> None:
        super().__init__(
            f"Model '{name}' is gated on Hugging Face. Accept the model terms at "
            f"https://huggingface.co/{repo} and set HF_TOKEN.",
            fix=f"export HF_TOKEN=<your token> && rawi pull {name}",
        )
        self.name = name
        self.repo = repo


class InstallError(RawiError):
    """Installing a model's optional dependencies failed or is not possible here."""

    http_status = 500
    error_type = "server_error"
    code = "install_failed"


class BadAudioError(RawiError):
    """Uploaded audio could not be decoded or is invalid."""

    http_status = 422
    error_type = "invalid_request_error"
    code = "bad_audio"


class FfmpegRequiredError(RawiError):
    """The requested audio format needs the ffmpeg binary."""

    http_status = 415
    error_type = "invalid_request_error"
    code = "ffmpeg_required"

    def __init__(self, fmt: str) -> None:
        super().__init__(
            f"The '{fmt}' audio format needs ffmpeg, which was not found on PATH.",
            fix="brew install ffmpeg  (macOS)  or  apt-get install ffmpeg  (Debian/Ubuntu)",
        )
        self.fmt = fmt


class ManifestError(RawiError):
    """A manifest file is not valid YAML or does not match the schema."""

    http_status = 500
    error_type = "server_error"
    code = "invalid_manifest"

    def __init__(self, source: str, detail: str) -> None:
        super().__init__(
            f"The model manifest {source} is invalid:\n{detail}",
            fix=f"Fix or remove {source} (see docs/MODELS.md for the schema)",
        )
        self.source = source


class DownloadError(RawiError):
    """A download failed (network, checksum, or an unexpected server answer)."""

    http_status = 502
    error_type = "server_error"
    code = "download_failed"


class EngineUnavailableError(RawiError):
    """The manifest names an engine this Rawi build cannot run."""

    http_status = 501
    error_type = "invalid_request_error"
    code = "engine_unavailable"

    def __init__(self, engine: str, reason: str) -> None:
        super().__init__(
            f"Engine '{engine}' is unavailable: {reason}.",
            fix="pip install --upgrade rawi-speech  (or pick another model: rawi models)",
        )
        self.engine = engine


class InvalidInputError(RawiError):
    """The request is well-formed but its content cannot be processed."""

    http_status = 400
    error_type = "invalid_request_error"
    code = "invalid_input"
