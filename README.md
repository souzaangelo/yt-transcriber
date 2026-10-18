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

Transcribe a single YouTube video, multiple URLs, or an entire playlist (defaults to `small` model, auto-detected language, automatic metadata context prompt, `int8` CPU quantization, and `./output` directory):

```bash
# Single video
uv run yt-transcriber "https://www.youtube.com/watch?v=VIDEO_ID"

# Playlist or multiple URLs
uv run yt-transcriber "https://www.youtube.com/playlist?list=PLAYLIST_ID" --hybrid

# Batch file (one URL per line)
uv run yt-transcriber --batch-file urls.txt
```

### Options

- `--batch-file`, `-b`: Path to a text file containing one video or playlist URL per line.
- `--no-playlist`: When a URL contains both a video and a playlist (`watch?v=...&list=...`), transcribe only the single video.
- `--model`, `-m`: Whisper model size (`tiny`, `base`, `small`, `medium`, `large-v3`, `turbo`, `large-v3-turbo`). Default: `small`.
- `--lang`, `-l`: Language code (e.g., `pt`, `en`). Default: auto-detect.
- `--format`, `-f`: Output format(s), comma-separated (`md`, `txt`, `json`, `srt`, or `all`). Default: `md`.
- `--hybrid`: Try extracting existing YouTube captions first (manual or auto-generated) in a few seconds, falling back to local `faster-whisper` only if captions are unavailable.
- `--prompt`: Additional context (`initial_prompt`) to guide Whisper's vocabulary.
- `--no-auto-prompt`: Disable automatic injection of video title, tags, and description into `initial_prompt`.
- `--hotwords`: Comma-separated list of domain terms/jargon to boost during transcription.
- `--output-dir`, `-o`: Directory to save the generated files. Default: `./output`.
- `--keep-audio`: Keep the downloaded audio file in the output directory after transcription.
- `--no-progress`: Disable interactive progress bars while keeping timestamped step logs.
- `--quiet`, `-q`: Suppress progress bars and intermediate logs, printing only the generated file paths.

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
