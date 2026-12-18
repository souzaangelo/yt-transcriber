"""Command-line interface and orchestration for yt-transcriber."""

import argparse
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from yt_transcriber import __version__
from yt_transcriber.downloader import (
    AudioDownloadError,
    download_audio,
    fetch_youtube_captions,
    resolve_video_urls,
)
from yt_transcriber.formatter import (
    build_batch_summary_card,
    build_initial_prompt,
    build_summary_card,
    format_elapsed_time,
    format_timestamp,
    group_segments_into_paragraphs,
    parse_output_formats,
    parse_url_list,
    render_output,
    resolve_unique_stem,
)
from yt_transcriber.models import BatchItemResult
from yt_transcriber.transcriber import (
    SUPPORTED_MODELS,
    TranscriptionError,
    load_whisper_model,
    transcribe_audio,
)


def _now_stamp() -> str:
    """Return the current local time formatted as [HH:MM:SS]."""
    return datetime.now().strftime("[%H:%M:%S]")


def _safe_print(
    text: str = "",
    *,
    stream: TextIO | None = None,
    flush: bool = False,
) -> None:
    """Write a line to stdout/stderr without crashing on legacy console encodings."""
    target = stream if stream is not None else sys.stdout
    try:
        print(text, file=target, flush=flush)
    except UnicodeEncodeError:
        encoding = getattr(target, "encoding", None) or "utf-8"
        safe_text = text.encode(encoding, errors="replace").decode(encoding)
        print(safe_text, file=target, flush=flush)


def _log_step(message: str, quiet: bool = False) -> None:
    """Print a timestamped status message unless quiet mode is active."""
    if not quiet:
        _safe_print(f"{_now_stamp()} {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with English user-facing descriptions."""
    parser = argparse.ArgumentParser(
        prog="yt-transcriber",
        description=(
            "Download audio from YouTube videos or playlists and generate "
            "transcripts using local AI (faster-whisper) or hybrid caption mode."
        ),
    )
    parser.add_argument(
        "urls",
        nargs="*",
        help="One or more YouTube video or playlist URLs.",
    )
    parser.add_argument(
        "--batch-file",
        "-b",
        type=Path,
        default=None,
        help="Path to a text file containing one URL per line for batch processing.",
    )
    parser.add_argument(
        "--no-playlist",
        action="store_true",
        help=(
            "When a URL points to a video inside a playlist, "
            "transcribe only that single video."
        ),
    )
    parser.add_argument(
        "--model",
        "-m",
        default="small",
        choices=SUPPORTED_MODELS,
        help="Local Whisper model size (default: small).",
    )
    parser.add_argument(
        "--lang",
        "-l",
        default=None,
        help="Language code (e.g. pt, en). Auto-detected when omitted.",
    )
    parser.add_argument(
        "--format",
        "-f",
        default="md",
        help=(
            "Comma-separated output format(s): "
            "md, txt, json, srt, or all (default: md)."
        ),
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help=(
            "Fetch existing YouTube captions first; "
            "fall back to local faster-whisper only if captions are unavailable."
        ),
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Additional context (initial_prompt) to guide Whisper vocabulary.",
    )
    parser.add_argument(
        "--no-auto-prompt",
        action="store_true",
        help="Disable automatic injection of video title/tags into the initial prompt.",
    )
    parser.add_argument(
        "--hotwords",
        default=None,
        help="Comma-separated list of terms or jargon to boost during transcription.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("output"),
        help="Directory where output files will be saved (default: ./output).",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Keep the downloaded audio file in the output directory.",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Suppress progress bars and intermediate status messages.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable interactive progress bars while keeping status messages.",
    )
    parser.add_argument(
        "--version",
        "-v",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _process_single_video(
    url: str,
    args: argparse.Namespace,
    output_formats: list[str],
    output_dir: Path,
    quiet: bool,
    show_progress: bool,
    shared_model_holder: list[Any],
    is_batch: bool,
    used_stems: set[str] | None = None,
) -> BatchItemResult:
    """Process a single video URL and return a BatchItemResult."""
    video_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="yt_transcriber_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)

        metadata = None
        result = None
        dl_elapsed = 0.0
        tr_elapsed = 0.0
        downloaded = None

        # Hybrid mode: attempt fast YouTube caption extraction first
        if args.hybrid and args.keep_audio:
            _log_step(
                "      Note: --keep-audio requires downloading the audio stream; "
                "using local Whisper transcription for this video.",
                quiet=quiet,
            )
        elif args.hybrid and not args.keep_audio:
            _log_step(
                f"[1/4] Hybrid mode: checking YouTube captions for {url} ...",
                quiet=quiet,
            )
            cap_start = time.perf_counter()
            try:
                metadata, caption_result = fetch_youtube_captions(
                    url,
                    preferred_lang=args.lang,
                )
            except AudioDownloadError as exc:
                msg = f"Failed to check captions: {exc}"
                _safe_print(f"{_now_stamp()} {msg}", stream=sys.stderr)
                return BatchItemResult(
                    url=url,
                    success=False,
                    elapsed_seconds=time.perf_counter() - video_start,
                    error_message=str(exc),
                )
            cap_elapsed = time.perf_counter() - cap_start

            if caption_result is not None:
                dl_elapsed = cap_elapsed
                result = caption_result
                duration_label = format_timestamp(metadata.duration_seconds)
                cap_time_label = format_elapsed_time(cap_elapsed)
                _log_step(
                    f"      Video: '{metadata.title}' ({metadata.channel}) | "
                    f"Duration: {duration_label}",
                    quiet=quiet,
                )
                _log_step(
                    f"[2/4] Captions retrieved ({result.model_name}, "
                    f"lang: {result.language}) in {cap_time_label}! "
                    "Skipping Whisper.",
                    quiet=quiet,
                )
            else:
                _log_step(
                    "      No matching captions found. "
                    "Falling back to local faster-whisper...",
                    quiet=quiet,
                )

        if result is None:
            # Step 1: Download audio and extract metadata
            _log_step(
                f"[1/4] Extracting metadata and downloading audio: {url}",
                quiet=quiet,
            )
            dl_start = time.perf_counter()
            try:
                downloaded = download_audio(
                    url,
                    tmp_dir,
                    show_progress=show_progress,
                )
            except AudioDownloadError as exc:
                _safe_print(
                    f"{_now_stamp()} Audio download failed: {exc}",
                    stream=sys.stderr,
                )
                return BatchItemResult(
                    url=url,
                    success=False,
                    elapsed_seconds=time.perf_counter() - video_start,
                    error_message=str(exc),
                )
            dl_elapsed = time.perf_counter() - dl_start

            metadata = downloaded.metadata
            duration_label = format_timestamp(metadata.duration_seconds)
            dl_time_label = format_elapsed_time(dl_elapsed)
            _log_step(
                f"      Video: '{metadata.title}' ({metadata.channel}) | "
                f"Duration: {duration_label} | Completed in {dl_time_label}",
                quiet=quiet,
            )

            # Step 2: Load local Whisper model (cached across batch items)
            if not shared_model_holder:
                _log_step(
                    f"[2/4] Loading Whisper model '{args.model}' (CPU int8)...",
                    quiet=quiet,
                )
                model_start = time.perf_counter()
                try:
                    loaded_model = load_whisper_model(model_name=args.model)
                except TranscriptionError as exc:
                    _safe_print(
                        f"{_now_stamp()} Failed to load model: {exc}",
                        stream=sys.stderr,
                    )
                    return BatchItemResult(
                        url=url,
                        success=False,
                        title=metadata.title,
                        elapsed_seconds=time.perf_counter() - video_start,
                        error_message=str(exc),
                    )
                model_elapsed = time.perf_counter() - model_start
                shared_model_holder.append(loaded_model)
                _log_step(
                    f"      Model ready in {format_elapsed_time(model_elapsed)}",
                    quiet=quiet,
                )
            else:
                _log_step(
                    f"[2/4] Reusing cached Whisper model '{args.model}' in memory...",
                    quiet=quiet,
                )

            whisper_model = shared_model_holder[0]

            # Build context prompt from video metadata unless disabled
            if args.no_auto_prompt:
                initial_prompt = args.prompt
            else:
                initial_prompt = build_initial_prompt(
                    metadata, custom_prompt=args.prompt
                )

            # Step 3: Transcribe audio with VAD and progress bar
            _log_step(
                f"[3/4] Transcribing audio (total duration: {duration_label})...",
                quiet=quiet,
            )
            tr_start = time.perf_counter()
            try:
                result = transcribe_audio(
                    audio_path=downloaded.audio_path,
                    model_name=args.model,
                    language=args.lang,
                    initial_prompt=initial_prompt,
                    hotwords=args.hotwords,
                    show_progress=show_progress,
                    model=whisper_model,
                )
            except TranscriptionError as exc:
                _safe_print(
                    f"{_now_stamp()} Transcription failed: {exc}",
                    stream=sys.stderr,
                )
                return BatchItemResult(
                    url=url,
                    success=False,
                    title=metadata.title,
                    elapsed_seconds=time.perf_counter() - video_start,
                    error_message=str(exc),
                )
            tr_elapsed = time.perf_counter() - tr_start
            _log_step(
                f"      Transcription completed in {format_elapsed_time(tr_elapsed)}",
                quiet=quiet,
            )

        assert metadata is not None
        assert result is not None

        # Step 4: Render and save requested output files
        formats_label = ", ".join(f".{fmt}" for fmt in output_formats)
        _log_step(
            f"[4/4] Formatting and saving file(s) ({formats_label})...",
            quiet=quiet,
        )
        paragraphs = group_segments_into_paragraphs(result.segments)
        active_stems = used_stems if used_stems is not None else set()
        safe_stem = resolve_unique_stem(
            metadata.title,
            metadata.video_id,
            active_stems,
        )

        saved_paths: list[str] = []
        for fmt in output_formats:
            content = render_output(fmt, metadata, result)
            out_path = output_dir / f"{safe_stem}.{fmt}"
            out_path.write_text(content, encoding="utf-8")
            saved_paths.append(str(out_path))

        saved_audio_str: str | None = None
        if args.keep_audio and downloaded is not None:
            saved_audio_path = output_dir / f"{safe_stem}{downloaded.audio_path.suffix}"
            shutil.copy2(downloaded.audio_path, saved_audio_path)
            saved_audio_str = str(saved_audio_path)

        total_elapsed = time.perf_counter() - video_start

        if quiet:
            for path_str in saved_paths:
                _safe_print(path_str)
        elif not is_batch:
            _safe_print()
            _safe_print(
                build_summary_card(
                    metadata=metadata,
                    result=result,
                    paragraph_count=len(paragraphs),
                    download_seconds=dl_elapsed,
                    transcription_seconds=tr_elapsed,
                    total_seconds=total_elapsed,
                    output_paths=saved_paths,
                    audio_path=saved_audio_str,
                )
            )

        return BatchItemResult(
            url=url,
            success=True,
            title=metadata.title,
            output_paths=tuple(saved_paths),
            elapsed_seconds=total_elapsed,
        )


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the CLI workflow and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        output_formats = parse_output_formats(args.format)
    except ValueError as exc:
        _safe_print(f"Format error: {exc}", stream=sys.stderr)
        return 2

    raw_urls: list[str] = list(args.urls or [])
    if args.batch_file is not None:
        batch_path: Path = args.batch_file
        if not batch_path.exists():
            _safe_print(
                f"Batch file not found: {batch_path}",
                stream=sys.stderr,
            )
            return 2
        file_urls = parse_url_list(batch_path.read_text(encoding="utf-8"))
        for u in file_urls:
            if u not in raw_urls:
                raw_urls.append(u)

    if not raw_urls:
        _safe_print(
            "Error: provide at least one URL or use --batch-file.",
            stream=sys.stderr,
        )
        return 2

    quiet: bool = bool(args.quiet)
    show_progress: bool = (
        not quiet and not bool(args.no_progress) and sys.stdout.isatty()
    )

    # Expand playlists unless --no-playlist was requested
    expanded_urls: list[str] = []
    for raw_url in raw_urls:
        try:
            resolved = resolve_video_urls(
                raw_url,
                expand_playlist=not bool(args.no_playlist),
            )
        except AudioDownloadError as exc:
            _safe_print(
                f"{_now_stamp()} Failed to expand playlist '{raw_url}': {exc}",
                stream=sys.stderr,
            )
            return 1
        if len(resolved) > 1:
            _log_step(
                f"Playlist detected ({len(resolved)} videos): {raw_url}",
                quiet=quiet,
            )
        for video_url in resolved:
            if video_url not in expanded_urls:
                expanded_urls.append(video_url)

    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    is_batch = len(expanded_urls) > 1
    shared_model_holder: list[Any] = []
    used_stems: set[str] = set()
    batch_results: list[BatchItemResult] = []
    batch_start = time.perf_counter()

    for idx, video_url in enumerate(expanded_urls, start=1):
        if is_batch and not quiet:
            _safe_print()
            _log_step(
                f"=== Processing video {idx}/{len(expanded_urls)}: {video_url} ===",
                quiet=quiet,
            )
        item_start = time.perf_counter()
        try:
            item_res = _process_single_video(
                url=video_url,
                args=args,
                output_formats=output_formats,
                output_dir=output_dir,
                quiet=quiet,
                show_progress=show_progress,
                shared_model_holder=shared_model_holder,
                is_batch=is_batch,
                used_stems=used_stems,
            )
        except Exception as exc:
            _safe_print(
                f"{_now_stamp()} Unexpected error processing '{video_url}': {exc}",
                stream=sys.stderr,
            )
            item_res = BatchItemResult(
                url=video_url,
                success=False,
                elapsed_seconds=time.perf_counter() - item_start,
                error_message=str(exc),
            )
        batch_results.append(item_res)

    total_batch_elapsed = time.perf_counter() - batch_start

    if is_batch and not quiet:
        _safe_print()
        _safe_print(build_batch_summary_card(batch_results, total_batch_elapsed))

    any_failed = any(not item.success for item in batch_results)
    return 1 if any_failed else 0


def main() -> None:
    """Entry point for the yt-transcriber script."""
    sys.exit(run_cli())
