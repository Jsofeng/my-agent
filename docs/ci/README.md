# CI and local quality gates

The GitHub Actions `ci-required` check runs on every pull request. From the `agents/` project directory, install pinned development tools with `python -m pip install -r requirements-dev.txt`, then run `make check`. CI invokes the same Make target. The phases are formatting, lint, strict Edith type checking, and fast tests in that order.

Use `make fix` to apply Ruff formatting and safe lint fixes. The individual commands are `make format-check`, `make lint`, `make typecheck`, and `make test-fast`. `make test-all` includes the real-model slow test when MiniLM is already cached. `scripts/test_edith.sh` runs the Edith tests and evaluation in offline mode; it requires `HF_HOME` to point to an existing local model cache.

Pytest has strict markers, a 30-second per-test timeout, and `pytest-socket` disables network access. Tests must not call Groq or access real accounts. Mark a test `slow` only when it requires the cached real MiniLM model; use `integration` for multiple application components. Fast CI selects `not slow and not integration`. Slow tests download the model in a dedicated workflow step, then set Hugging Face offline flags before running tests.

The Edith coverage floor is 77.3 percent, measured against the complete local suite. Changed-line coverage must be at least 80 percent for pull requests. CI uploads `coverage.xml`. Raise the floor after improving coverage; do not lower it without a reviewed decision.

The slow workflow checks retrieval quality on a fixed set of 20 held-out queries. The current baseline is recall@3=0.70 and recall@5=0.70, with an allowed absolute drop of 0.05. The 10,000-memory latency baseline is 2.452 ms median; the workflow fails above 2x that number. Dev queries can guide tuning; held-out queries and their thresholds must not be used for tuning. Baseline changes require a reviewed explanation and the recorded command output.

When a check fails, reproduce it with the matching Make target, fix the source or test, then run `make check`. Tests use fake LLMs and deterministic embeddings, temporary SQLite/index files, and synthetic fixture data. Add tests under `tests/edith/` for Edith functionality or next to the relevant legacy module. The structure guard requires each top-level tool module to have a test file or a named, reasoned exception; remove exceptions when a deterministic test becomes possible.

Every function decorated with smolagents `@tool` must have annotations and an `Args:` docstring section. Changes to `edith/db/migrations.py` require an updated migration test. Strict marker checks catch misspelled markers. CI compares collected pytest cases with the PR base and fails if the count drops.

For dependency changes, update pinned requirements and review Dependabot/dependency-review results. `pip-audit` blocks known vulnerabilities. A temporary exception must be added to `agents/ci/pip_audit_allowlist.json` with the advisory ID, a specific reason, and an expiry no more than 30 days away; the wrapper ignores only unexpired IDs. Remove the entry as soon as a fix is available. Do not add permanent ignores or secret values.

Workflow YAML is checked with actionlint in `ci-required`; YAML/TOML syntax also receives local validation. Secret scanning runs against the PR diff. The tracked-data guard rejects `data/`, database, FAISS, `.env`, token, and credential paths. Never commit real user memories or private runtime files.

To add a new code area, create its test directory/module and use directory-wide Ruff/mypy/pytest discovery; no workflow edits should be needed. To add a marker, declare it in `pyproject.toml`. To add a check, put its command in a script or Make target and invoke the same command from CI. To add a required status, update the stable aggregate job and `docs/ci/BRANCH_PROTECTION.md` together. GitHub Actions run from the repository root; application sources and Make targets live under `agents/`.

There is no deployment target. Version tags `v*.*.*` run checks, create a source snapshot from tracked files, generate notes from commit messages, and publish a GitHub Release. No environment deployment is configured.
