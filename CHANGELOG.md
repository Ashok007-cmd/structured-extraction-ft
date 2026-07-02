# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-07-02

### Added
- Optional Bearer-token API authentication (`EXTRACT_API_KEY`), gating both
  `/v1/extract` and `/metrics`, compared with `hmac.compare_digest` (constant-time).
- Request-correlation ID (`X-Request-ID`) on every response for log correlation.
- `.dockerignore` to prevent `.env`, `.git/`, and pickle-based training
  checkpoints from leaking into Docker build contexts.
- `.github/dependabot.yml`: weekly automated dependency PRs for pip and
  GitHub Actions.
- Trivy dependency vulnerability scan in CI (report-only).
- `scripts/utils/prompts.py`: single source of truth for the extraction
  prompt template, shared by `data/generate_dataset.py` and
  `serving/inference.py`.
- Two-round independent security/functional audit documented in
  `docs/IMPROVEMENT_AND_SECURITY_REPORT.md`, including a live penetration
  test of the serving API and an end-to-end run of the real training +
  serving pipeline on the project's target hardware (GTX 1650).

### Fixed
- **CVE-2026-54283** (Starlette DoS via `request.form()` limits bypass):
  pinned `starlette>=1.3.1`.
- Non-constant-time API key comparison (timing side-channel, CWE-208).
- Training crashed on current dependency versions
  (`_amp_foreach_non_finite_check_and_unscale_cuda not implemented for BFloat16`):
  `transformers`'s deprecated `torch_dtype=` kwarg no longer reliably overrode
  the checkpoint's native dtype, and `torch.cuda.is_bf16_supported()` now
  returns `True` for this GPU. Switched to `dtype=` and derived the Trainer's
  `fp16`/`bf16` flags from a live hardware check instead of the YAML config
  string.
- Train/serve prompt skew: `serving/inference.py`'s extraction prompt didn't
  match the system+user message format the model was actually fine-tuned on,
  degrading real-world extraction quality. Both now import the same template
  from `scripts/utils/prompts.py`.
- Real mypy crash caused by `data/` being the only first-party package
  missing `__init__.py`.
- CI's `mypy` invocation scoped to project packages instead of the whole
  repo root (was also walking `.venv/`, `dist/`, `outputs/`).
- `aquasecurity/trivy-action` pinned to a nonexistent tag (`0.28.0` instead
  of `v0.36.0`), which broke the CI run that introduced it.

### Changed
- `SECURITY.md` rewritten to match actual current behavior (was documenting
  "no auth by design" after auth had already been added).
- README: documented `EXTRACT_API_KEY`/`EXTRACT_INCLUDE_RAW_OUTPUT`/
  `EXTRACT_INFERENCE_TIMEOUT_SECONDS`; added a "Security & Engineering
  Practices" section and an explicit scope note on the reported eval numbers
  (measured on held-out examples from the same synthetic template family
  used for training — a real generalization gap exists on novel prose).

### Added (from earlier unreleased work, now released)
- GHCR Docker image publishing workflow (`.github/workflows/docker-publish.yml`): builds and pushes serving and training images to GitHub Container Registry on every push to `main` and on tagged releases. Resolves "No packages published" in the GitHub Packages sidebar.
- Docker build smoke test job in CI (`ci.yml`) that validates the serving image builds correctly on every PR.
- `ruff format --check` step in CI for consistent code formatting enforcement.

### Changed (from earlier unreleased work, now released)
- README completely overhauled: centered hero section with brain emoji, 7 live status badges (CI, Docker, License, Python, Ruff, GHCR, PyPI), cleaner Results table, improved Quick Start with Docker pull instructions, and a dedicated Docker Images section.
- `pyproject.toml`: fixed author name to "Ashok Kumar V" with email; added GPU NVIDIA CUDA and Python library classifiers; added Documentation and GHCR Docker URLs to project URLs.
- CI workflow renamed jobs to descriptive names ("Lint & Type-check", "Test Suite (CPU-only)").

## [0.1.0] - Initial commit

### Added
- Open-source project scaffolding: `LICENSE` (Apache-2.0), `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `SECURITY.md`, issue/PR templates.
- Continuous integration workflow (lint, type-check, memory-capped tests).
- Pre-commit hooks for linting and formatting.
- Real-time inference API (`serving/`) built with FastAPI, including
  `/v1/extract`, `/healthz`, `/readyz`, and `/metrics` endpoints.
- `[project]` metadata and optional dependency groups in `pyproject.toml`.
- Serving Docker image and `docker-compose.yml`.
- Architecture and deployment documentation.

### Fixed
- Fixed an out-of-memory crash in `tests/test_run_sft.py` and
  `tests/test_run_dpo.py` caused by globally mocking `builtins.open` with a
  bare `MagicMock`, which made `yaml.safe_load()` loop forever and exhaust
  system memory. Tests now mock only the config-loading function and load a
  real config object pointed at a temporary output directory.

### Added
- QLoRA SFT pipeline (`scripts/run_sft.py`) for structured JSON extraction
  using Qwen2.5-1.5B-Instruct.
- DPO preference-tuning pipeline (`scripts/run_dpo.py`).
- Dataset generation (`data/generate_dataset.py`) and evaluation
  (`scripts/evaluate.py`) tooling.
- Full pipeline orchestration (`scripts/full_pipeline.py`) and report
  generation (`scripts/generate_report.py`).
