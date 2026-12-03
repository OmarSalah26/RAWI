"""Real tiny-voca-arabic synthesis. Run with: uv run pytest -m slow"""

from __future__ import annotations

import io
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from rawi.cli import app
from rawi.engines.tts.tiny_voca import TinyVocaEngine
from rawi.registry.manifest import Registry
from rawi.registry.store import Store

pytestmark = pytest.mark.slow

PARAGRAPHS = """
تقع مدينة القاهرة على ضفاف نهر النيل، وهي من أكبر المدن في العالم العربي وأكثرها سكانا. يزورها
كل عام ملايين السياح الذين يأتون لرؤية الأهرامات والمتاحف والأسواق القديمة، ويستمتعون بالطعام
المصري الشهير وبكرم أهلها.

العلم نور، والجهل ظلام. ومن جد وجد، ومن زرع حصد. لذلك يحرص الآباء والأمهات على تعليم أبنائهم
منذ الصغر، ويشجعونهم على القراءة والبحث والتفكير، لأن المعرفة هي أساس التقدم والنجاح في الحياة.

يبلغ عدد سكان المدينة 2,500,000 نسمة، ونسبة الشباب فيها 35%. وتعمل الحكومة على بناء المدارس
والمستشفيات والطرق الجديدة، وتوفير فرص العمل للشباب، وتحسين الخدمات العامة في جميع الأحياء.
"""


@pytest.fixture(scope="module")
def engine(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TinyVocaEngine]:
    store = Store(tmp_path_factory.mktemp("models"))
    local = store.pull(Registry.load().get("tiny-voca-ar"))
    e = TinyVocaEngine(local.spec, local.path)
    e.load()
    yield e
    e.unload()


def test_short_sentence(engine: TinyVocaEngine) -> None:
    result = engine.synthesize("مرحبًا بكم في راوي")
    assert result.sample_rate == 24000
    assert result.duration_s > 0.5
    assert not np.isnan(result.audio).any()
    assert float(np.abs(result.audio).max()) > 0.01  # not silence


def test_long_text_over_phoneme_budget(engine: TinyVocaEngine) -> None:
    from rawi.vendor.tiny_voca_ar import text

    total = sum(len(text.phonemize(p)) for p in PARAGRAPHS.split("\n\n") if p.strip())
    assert total > 500
    result = engine.synthesize(PARAGRAPHS)
    assert result.duration_s > 20
    assert not np.isnan(result.audio).any()


def test_cli_run_writes_wav(isolated_env: Path, tmp_path: Path) -> None:
    out = tmp_path / "hello.wav"
    r = CliRunner().invoke(app, ["run", "tiny-voca-ar", "مرحبًا بكم في راوي", "-o", str(out), "-y"])
    assert r.exit_code == 0, r.output
    with wave.open(io.BytesIO(out.read_bytes())) as w:
        assert w.getframerate() == 24000
        assert w.getnframes() > 12000
