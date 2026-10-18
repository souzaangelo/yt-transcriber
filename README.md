# yt-transcriber

A command-line tool to download YouTube audio and transcribe it locally using `faster-whisper`, generating structured Markdown (`.md`) files with metadata and paragraph timestamps.

## Requirements

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) package manager

*(No external `ffmpeg` installation is required; audio decoding is handled natively by PyAV bundled with `faster-whisper`).*

## Installation

Clone the repository and synchronize the environment:

```bash
uv sync
```

## Usage

Transcribe a single YouTube video (defaults to `base` model, auto-detected language, `int8` CPU quantization, and `./output` directory):

```bash
uv run yt-transcriber "https://www.youtube.com/watch?v=VIDEO_ID"
```

### Options

- `--model`: Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`). Default: `base`.
- `--lang`: Language code (e.g., `pt`, `en`). Default: auto-detect.
- `--output-dir`, `-o`: Directory to save the generated Markdown file. Default: `./output`.
- `--keep-audio`: Keep the downloaded audio file in the output directory after transcription.

## Development & Testing

Run linter and formatter checks:

```bash
uv run ruff check .
uv run ruff format --check .
```

Run tests:

```bash
uv run pytest
```
