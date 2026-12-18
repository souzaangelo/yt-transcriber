# Contributing to yt-transcriber

Thank you for your interest in contributing to **yt-transcriber**!

## Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/souzaangelo/yt-transcriber.git
   cd yt-transcriber
   ```
2. Install dependencies with [`uv`](https://docs.astral.sh/uv/):
   ```bash
   uv sync
   ```
3. Verify everything works locally:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run pytest
   ```

## Architecture Guidelines

- Keep pure domain and formatting logic (no network, disk, or clock I/O) in `src/yt_transcriber/formatter.py` and `src/yt_transcriber/models.py` so it can be unit-tested without heavy mocks.
- Keep I/O boundaries isolated in `downloader.py`, `transcriber.py`, and `cli.py`.
- Avoid adding new runtime dependencies unless the Python standard library or existing dependencies are insufficient.

## Pull Request Workflow

1. Create a focused branch from `main` using a descriptive name (`feat/...`, `fix/...`, `docs/...`, `refactor/...`, `chore/...`).
2. For bug fixes, add a regression test that reproduces the issue before applying the fix.
3. Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`) in English.
4. Ensure Ruff lint/format checks and `pytest` pass cleanly before opening your pull request.
5. In your PR description, clearly explain **Why**, **What**, **How tested**, and any **Risks/notes**, referencing related issues (`Closes #N`).
