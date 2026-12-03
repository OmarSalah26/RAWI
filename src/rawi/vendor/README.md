# Vendored third-party code

Code here is copied from other projects so Rawi can run without their packaging constraints.
Each file carries a header naming its source and license. Weights are never vendored: they
are downloaded by `rawi pull` (see `src/rawi/registry/models.yaml`).

## `tiny_voca_ar/` — tiny-voca-arabic MSA front end

- Source: Hugging Face Space [`oddadmix/tiny-voca-arabic`](https://huggingface.co/spaces/oddadmix/tiny-voca-arabic),
  commit `64e3e2ae08f7553c38f280a58f05b955a0c296f4`, folder `tiny_voca_ar/`.
- License: Apache-2.0 (`tiny_voca_ar/LICENSE`). Based on tiny-voca by Muhammed Nazeem (`n4ze3m/tiny-voca`).
- Matches the front end the ONNX model was trained with: `text.frontend_fingerprint()` equals
  `frontend_fingerprint` in the model's `onnx/model.json` (`8b5781d0…32c2`).
- Patches (marked `# rawi patch`):
  - `arabic_frontend.py`: imports the vendored `catt_tashkeel`; new `configure_diacritizer()`
    takes the ONNX paths from the model store instead of downloading at first use.
  - `text.py`: the phrase → diacritization cache is cleared once it passes 4096 entries, so a
    long-running server does not grow without bound.
  - `__init__.py`: added (the Space uses it as a namespace package).
- Not vendored: `app.py` (Gradio demo; its chunking logic is reimplemented in
  `rawi/text/arabic.py` and `rawi/engines/tts/tiny_voca.py`).

## `catt_tashkeel/` — CATT Arabic diacritizer (ONNX)

- Source: PyPI [`catt-tashkeel` 1.0.2](https://pypi.org/project/catt-tashkeel/1.0.2/)
  (wheel sha256 `2778c976c72f9d61fa1feae931aa0ee0439ad87184c4c3172b621896d2ee20e5`), project
  [abjadai/catt](https://github.com/abjadai/catt). `models.py` is the variant from the same
  tiny-voca-arabic Space commit (adds ONNX session options read from `CATT_THREADS`).
  All five files were checked byte-for-byte (sha256) against the Space.
- License: Apache-2.0 (`catt_tashkeel/LICENSE`).
- Why vendored: the PyPI package depends on `onnxruntime-gpu`; Rawi uses CPU `onnxruntime`.
- Patches (marked `# rawi patch`) in `models.py`:
  - No runtime download: `_download_models()` raises with the fix command `rawi pull tiny-voca-ar`
    (weights are a manifest asset: GitHub release `abjadai/catt` v2 `ed_model_onnx.zip`).
  - `tqdm` and `urllib` removed; `print()` on load replaced by `logging`.

## `supertonic/` — Supertonic text front end

- Source: GitHub [`supertone-inc/supertonic`](https://github.com/supertone-inc/supertonic),
  commit `1e9799e964ea4c0dad7cde993b65c3c813a7b373`, file `py/helper.py`
  (sha256 `b14b1da8a018aa4db6ca8cbb927c32590bfc889b49116ea344c56e8351d94279`).
- License: MIT (`supertonic/LICENSE`), Copyright (c) 2025 Supertone Inc. The model weights
  (`Supertone/supertonic-3`) are OpenRAIL-M and are downloaded by `rawi pull supertonic-3`.
- Kept verbatim: `AVAILABLE_LANGS`, `UnicodeProcessor` (text normalization, language tags,
  character ids), `length_to_mask`, `get_latent_mask`.
- Patches (marked `# rawi patch`): the indexer file is opened as UTF-8; `load_voice_style()`
  reads one style file and returns `(style_ttl, style_dp)` instead of a batched `Style`.
- Not vendored: the ONNX inference loop and text chunking (reimplemented in
  `rawi/engines/tts/supertonic.py`, using `rawi/text/arabic.py` for sentence splitting),
  timers and file helpers.
