"""I/O boundary for downloading YouTube audio, captions, and metadata via yt-dlp."""

import unicodedata
from pathlib import Path
from typing import Any

import yt_dlp
from tqdm import tqdm
from yt_dlp.utils import DownloadError

from yt_transcriber.formatter import (
    extract_playlist_video_urls,
    parse_youtube_json3_subtitles,
    select_best_subtitle_track,
    validate_youtube_url,
)
from yt_transcriber.models import (
    DownloadedAudio,
    TranscriptionResult,
    VideoMetadata,
)

MAX_CAPTION_BYTES = 10 * 1024 * 1024  # 10 MB safety ceiling for subtitle payloads
_ALLOWED_EXTRACTORS = ["youtube", "youtube:tab"]


class AudioDownloadError(RuntimeError):
    """Raised when downloading or extracting video information fails."""


def _build_video_metadata(info: dict[str, Any], fallback_url: str) -> VideoMetadata:
    """Construct a VideoMetadata instance from a yt-dlp info dictionary."""
    raw_tags = info.get("tags") or []
    tags = tuple(str(tag).strip() for tag in raw_tags if str(tag).strip())

    raw_title = " ".join(
        str(info.get("title") or "Untitled Video").splitlines()
    ).strip()
    raw_channel = " ".join(
        str(
            info.get("uploader") or info.get("channel") or "Unknown Channel"
        ).splitlines()
    ).strip()

    return VideoMetadata(
        video_id=str(info.get("id") or "unknown").strip(),
        title=unicodedata.normalize("NFC", raw_title),
        channel=unicodedata.normalize("NFC", raw_channel),
        url=str(info.get("webpage_url") or fallback_url).strip(),
        duration_seconds=int(info.get("duration") or 0),
        upload_date=str(info.get("upload_date") or "").strip(),
        tags=tags,
        description=str(info.get("description") or ""),
    )


def resolve_video_urls(url: str, expand_playlist: bool = True) -> list[str]:
    """Expand a YouTube playlist URL into individual video URLs using flat extraction.

    If `expand_playlist` is False or the URL is not a playlist, returns `[url]`.
    """
    try:
        validated_url = validate_youtube_url(url)
    except ValueError as exc:
        raise AudioDownloadError(str(exc)) from exc

    is_playlist_url = "list=" in validated_url or "/playlist" in validated_url
    if not expand_playlist or not is_playlist_url:
        return [validated_url]

    ydl_opts: dict[str, Any] = {
        "extract_flat": "in_playlist",
        "noplaylist": False,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "skip_download": True,
        "allowed_extractors": _ALLOWED_EXTRACTORS,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(validated_url, download=False)
            if not isinstance(info, dict):
                return [validated_url]
            return extract_playlist_video_urls(info, fallback_url=validated_url)
    except Exception as exc:
        raise AudioDownloadError(
            f"Failed to expand playlist '{validated_url}': {exc}"
        ) from exc


def fetch_youtube_captions(
    url: str,
    preferred_lang: str | None = None,
) -> tuple[VideoMetadata, TranscriptionResult | None]:
    """Extract video metadata and attempt to fetch official or auto YouTube captions.

    Does not download the audio stream. Returns `(metadata, TranscriptionResult)`
    when a valid subtitle track is available, or `(metadata, None)` when no
    captions match so the caller can fall back to local Whisper transcription.
    """
    try:
        validated_url = validate_youtube_url(url)
    except ValueError as exc:
        raise AudioDownloadError(str(exc)) from exc

    ydl_opts: dict[str, Any] = {
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "skip_download": True,
        "allowed_extractors": _ALLOWED_EXTRACTORS,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(validated_url, download=False)
            if info is None:
                raise AudioDownloadError(
                    f"Could not extract video information for URL: {validated_url}"
                )

            metadata = _build_video_metadata(info, validated_url)
            track = select_best_subtitle_track(
                subtitles=info.get("subtitles"),
                automatic_captions=info.get("automatic_captions"),
                preferred_lang=preferred_lang,
                video_lang=info.get("language"),
            )
            if track is None:
                return metadata, None

            sub_url, sub_lang, is_auto = track
            if not sub_url.startswith("https://"):
                return metadata, None
            try:
                with ydl.urlopen(sub_url) as response:
                    raw_bytes = response.read(MAX_CAPTION_BYTES + 1)
                    if len(raw_bytes) > MAX_CAPTION_BYTES:
                        return metadata, None
                    raw_json = raw_bytes.decode("utf-8", errors="replace")
            except Exception:
                # Fall back to Whisper if YouTube rate-limits (HTTP 429) captions
                return metadata, None
    except DownloadError as exc:
        raise AudioDownloadError(
            f"Failed to extract video info from '{validated_url}': {exc}"
        ) from exc
    except Exception as exc:
        if isinstance(exc, AudioDownloadError):
            raise
        raise AudioDownloadError(
            f"Unexpected error while fetching captions from '{validated_url}': {exc}"
        ) from exc

    segments = parse_youtube_json3_subtitles(raw_json)
    if not segments:
        return metadata, None

    source_model = "youtube-auto-captions" if is_auto else "youtube-manual-captions"
    return (
        metadata,
        TranscriptionResult(
            segments=segments,
            language=sub_lang,
            language_probability=1.0,
            model_name=source_model,
        ),
    )


def download_audio(
    url: str,
    output_dir: Path,
    show_progress: bool = True,
) -> DownloadedAudio:
    """Download the best native audio stream from a single YouTube video URL.

    Uses formats directly supported by PyAV (m4a/webm/mp3) so external ffmpeg
    is not required on the host machine.
    """
    try:
        validated_url = validate_youtube_url(url)
    except ValueError as exc:
        raise AudioDownloadError(str(exc)) from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(output_dir / "%(id)s.%(ext)s")

    pbar: tqdm[Any] | None = None
    last_downloaded = 0

    def _progress_hook(status: dict[str, Any]) -> None:
        nonlocal pbar, last_downloaded
        if not show_progress:
            return

        state = status.get("status")
        if state == "downloading":
            total = status.get("total_bytes") or status.get("total_bytes_estimate")
            downloaded = int(status.get("downloaded_bytes") or 0)
            if pbar is None:
                pbar = tqdm(
                    total=int(total) if total else None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc="  Download",
                    leave=True,
                )
            delta = downloaded - last_downloaded
            if delta > 0:
                pbar.update(delta)
                last_downloaded = downloaded
        elif state == "finished" and pbar is not None:
            if pbar.total and last_downloaded < pbar.total:
                pbar.update(pbar.total - last_downloaded)
            pbar.close()
            pbar = None

    ydl_opts: dict[str, Any] = {
        "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "progress_hooks": [_progress_hook],
        "allowed_extractors": _ALLOWED_EXTRACTORS,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(validated_url, download=True)
            if info is None:
                raise AudioDownloadError(
                    f"Could not extract video information for URL: {validated_url}"
                )
            prepared_filename = ydl.prepare_filename(info)
    except DownloadError as exc:
        raise AudioDownloadError(
            f"Failed to download audio from '{validated_url}': {exc}"
        ) from exc
    except Exception as exc:
        if isinstance(exc, AudioDownloadError):
            raise
        raise AudioDownloadError(
            f"Unexpected error while downloading '{validated_url}': {exc}"
        ) from exc
    finally:
        if pbar is not None:
            pbar.close()

    audio_path = Path(prepared_filename)
    if not audio_path.exists():
        raise AudioDownloadError(
            f"Audio file was not created at expected path: {audio_path}"
        )

    metadata = _build_video_metadata(info, validated_url)
    return DownloadedAudio(metadata=metadata, audio_path=audio_path)
