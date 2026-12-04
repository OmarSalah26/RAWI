# Rawi documentation website

Source for the Rawi docs site, built with [MkDocs](https://www.mkdocs.org/) and
[Material for MkDocs](https://squidfunk.github.io/mkdocs-material/).

```bash
pip install -r website/requirements.txt
mkdocs serve -f website/mkdocs.yml          # live preview at http://127.0.0.1:8000
mkdocs build -f website/mkdocs.yml --strict # static HTML in website/site/
```

- Pages live in `website/docs/`; the navigation is the `nav:` list in `website/mkdocs.yml`.
- Arabic pages are under `website/docs/ar/` and wrap their content in
  `<div dir="rtl" markdown>` so they render right to left.
- Facts about models come from `src/rawi/registry/models.yaml`; commands come from
  `src/rawi/cli.py`. Update the docs in the same PR when either changes.
- `docs/` at the repository root holds the internal plan and design notes, not the website.
