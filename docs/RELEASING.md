# Releasing Rawi to PyPI

Rawi is published to [PyPI](https://pypi.org/project/rawi-speech/) by the GitHub workflow
[`.github/workflows/publish.yml`](../.github/workflows/publish.yml), using
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/): PyPI trusts that workflow in this
repository, so no password or API token is stored anywhere.

On PyPI the package is named **`rawi-speech`**, because `rawi` was not available. That name is
only used to install it (`pip install rawi-speech`); the project, the `rawi` command and
`import rawi` are still Rawi.

Two rules to remember:

- **A version number can be uploaded only once, ever.** If a release is wrong, fix it and release
  the next version (`0.1.1`). Deleting a release does not free its number.
- **Practise on TestPyPI** (test.pypi.org), a separate copy of PyPI for rehearsals.

## One-time setup

1. **Accounts.** Register on [pypi.org](https://pypi.org/account/register/) and
   [test.pypi.org](https://test.pypi.org/account/register/) (two separate accounts), confirm the
   email, and turn on two-factor authentication on both.
2. **GitHub environments.** In the repository, open **Settings → Environments → New environment**
   and create `pypi` and `testpypi`. Optionally add yourself as a *required reviewer* on `pypi`,
   so every real upload waits for your click.
3. **Pending publishers.** On pypi.org open **Account → Publishing**
   (<https://pypi.org/manage/account/publishing/>), choose **GitHub**, and add:

   | Field | Value |
   | --- | --- |
   | PyPI Project Name | `rawi-speech` |
   | Owner | `OmarSalah26` |
   | Repository name | `RAWI` |
   | Workflow name | `publish.yml` |
   | Environment name | `pypi` |

   Do the same on test.pypi.org (<https://test.pypi.org/manage/account/publishing/>) with
   environment name `testpypi`. "Pending" means the project is created by the first upload.

## Check the package locally (optional)

```bash
uv build                       # writes dist/rawi-<version>.tar.gz and dist/rawi-<version>-py3-none-any.whl
uvx twine check --strict dist/*  # must say PASSED for both
```

`dist/` is git-ignored; never commit it.

## Practice run on TestPyPI

1. In the repository's **Actions** tab, pick **Publish to PyPI** and click **Run workflow** on the
   branch you want to test. It builds and uploads the current `__version__` to TestPyPI.
   To keep the real number free, use a pre-release version such as `0.1.0rc1` for practice.
2. Install it from TestPyPI (dependencies come from the real PyPI):

   ```bash
   pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ rawi==0.1.0rc1
   rawi version
   ```

3. Check the page at <https://test.pypi.org/project/rawi-speech/>: the poster image and links should work.

## Real release

1. Set the version in **one place**, `src/rawi/__init__.py`:

   ```python
   __version__ = "0.1.0"
   ```

2. In `CHANGELOG.md`, rename `## [Unreleased]` to `## [0.1.0] - YYYY-MM-DD` and start a new empty
   `## [Unreleased]` above it.
3. Commit, open a pull request, and merge it into `main`.
4. Tag the merged commit and push the tag:

   ```bash
   git switch main && git pull
   git tag v0.1.0
   git push origin v0.1.0
   ```

5. Watch the run in the **Actions** tab (approve it if you set a required reviewer). The workflow
   stops with an error if the tag and `__version__` differ. The same tag also publishes the Docker
   images (`docker.yml`).
6. A minute later: <https://pypi.org/project/rawi-speech/>, and `pip install rawi-speech` works everywhere.

## After the first release

Replace the `"rawi-speech @ git+https://github.com/OmarSalah26/RAWI"` install commands in `README.md`,
`docs/INSTALL.md` and the documentation website (OmarSalah26/RAWI-docs) with plain `rawi` (for example
`pip install rawi-speech`, `uv tool install rawi-speech`, `pip install "rawi-speech[qwen]"`), and remove the
"not on PyPI yet" notes.

## Troubleshooting

| Error | Cause and fix |
| --- | --- |
| `File already exists` | That version was uploaded before. Bump `__version__` and release again. |
| `invalid-publisher` | A field in the pending publisher differs from the workflow: owner, repository, `publish.yml`, or environment name (case-sensitive). |
| Tag does not match `__version__` | Set `__version__` to the tag's number, commit, delete the tag (`git push --delete origin vX.Y.Z`, `git tag -d vX.Y.Z`) and tag the new commit. |
| Workflow did not start | The tag must start with `v`, and `publish.yml` must already be on the tagged commit. |
| `pip install "rawi-speech[chatterbox,f5]"` fails | Expected: `chatterbox` must be installed on its own. |
