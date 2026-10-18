"""I/O boundary for downloading YouTube audio and extracting metadata via yt-dlp."""

from pathlib import Path
from typing import Any

import yt_dlp
from yt_dlp.utils import DownloadError

from yt_transcriber.models import DownloadedAudio, VideoMetadata


class AudioDownloadError(RuntimeError):
    """Raised when downloading or extracting video information fails."""


def download_audio(url: str, output_dir: Path) -> DownloadedAudio:
    """Download the best native audio stream from a single YouTube video URL.

    Uses formats directly supported by PyAV (m4a/webm/mp3) so external ffmpeg
    is not required on the host machine.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    outtmpl = str(output_dir / "%(id)s.%(ext)s")

    ydl_opts: dict[str, Any] = {
        "format": "bestaudio[ext=m4a]/bestaudio[ext=webm]/bestaudio",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if info is None:
                raise AudioDownloadError(
                    f"Could not extract video information for URL: {url}"
                )
            prepared_filename = ydl.prepare_filename(info)
    except DownloadError as exc:
        raise AudioDownloadError(
            f"Failed to download audio from '{url}': {exc}"
        ) from exc
    except Exception as exc:
        if isinstance(exc, AudioDownloadError):
            raise
        raise AudioDownloadError(
            f"Unexpected error while downloading '{url}': {exc}"
        ) from exc

    audio_path = Path(prepared_filename)
    if not audio_path.exists():
        raise AudioDownloadError(
            f"Audio file was not created at expected path: {audio_path}"
        )

    metadata = VideoMetadata(
        video_id=str(info.get("id") or "unknown"),
        title=str(info.get("title") or "Untitled Video"),
        channel=str(info.get("uploader") or info.get("channel") or "Unknown Channel"),
        url=str(info.get("webpage_url") or url),
        duration_seconds=int(info.get("duration") or 0),
        upload_date=str(info.get("upload_date") or ""),
    )

    return DownloadedAudio(metadata=metadata, audio_path=audio_path)
