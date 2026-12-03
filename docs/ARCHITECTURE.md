# Rawi architecture

This file records design decisions as they are made. The full design is in
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) §4.

## Layers

```
cli.py ─┐                       ┌─ registry/ (manifest + local store)
        ├─ engines/factory.py ──┤
server/ ┘   (lazy imports)      └─ engines/{tts,stt}/*  ── vendor/ (third-party front ends)
```

- **Registry** (`registry/manifest.py`, `models.yaml`): which models exist. **Store**
  (`registry/store.py`): what is downloaded under `RAWI_HOME/models/<name>/`.
- **Engines** are synchronous and framework-free (numpy in, dataclasses out). The factory imports
  an engine module only when a model of that engine is used, so `rawi --help` never loads
  onnxruntime, torch or CTranslate2.

## TTS: tiny-voca-arabic (M2)

Pipeline: `normalize` → numbers to words → split into sentences → per sentence: CATT
diacritization → rule-based MSA phonemes → ONNX acoustic model → join with 120 ms silences.

### Decision: the diacritizer stays in the base install (no torch)

The plan anticipated that the CATT diacritizer might need torch, which would have forced an
optional `rawi[tashkeel]` extra and a "pre-diacritized input only" fallback. Inspection of the
tiny-voca-arabic Space (2026-12-03) showed CATT runs on **onnxruntime only** (encoder + decoder
ONNX, ~93 MB, downloaded from GitHub release `abjadai/catt` v2). So:

- CATT is always on; manual tashkeel in the input is still respected by the model.
- Base install dependencies stay light: `onnxruntime`, `numpy`. No torch.
- CATT weights are a manifest `assets` entry fetched by `rawi pull`, never at runtime.

### Phoneme budget

`onnx/model.json` declares `max_tokens: 512`; like the reference demo we keep a 12-token margin
(budget 500). A sentence over budget is split at clause punctuation, then into halves between
words, recursively. A single word over budget is skipped with a warning.

### Front-end fidelity

The vendored front end must be the one the model was trained with. `model.json` carries a
`frontend_fingerprint`; the engine logs a warning at load if the vendored front end's fingerprint
differs, and a unit test pins the expected value.
