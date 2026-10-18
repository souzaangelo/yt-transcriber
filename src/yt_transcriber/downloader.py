"""I/O boundary for downloading YouTube audio and extracting metadata via yt-dlp."""

from pathlib import Path
from typing import Any

import yt_dlp
from tqdm import tqdm
from yt_dlp.utils import DownloadError

from yt_transcriber.models import DownloadedAudio, VideoMetadata


class AudioDownloadError(RuntimeError):
    """Raised when downloading or extracting video information fails."""


def download_audio(
    url: str,
    output_dir: Path,
    show_progress: bool = True,
) -> DownloadedAudio:
    """Download the best native audio stream from a single YouTube video URL.

    Uses formats directly supported by PyAV (m4a/webm/mp3) so external ffmpeg
    is not required on the host machine.
    """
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
    finally:
        if pbar is not None:
            pbar.close()

    audio_path = Path(prepared_filename)
    if not audio_path.exists():
        raise AudioDownloadError(
            f"Audio file was not created at expected path: {audio_path}"
        )

    raw_tags = info.get("tags") or []
    tags = tuple(str(tag).strip() for tag in raw_tags if str(tag).strip())

    metadata = VideoMetadata(
        video_id=str(info.get("id") or "unknown"),
        title=str(info.get("title") or "Untitled Video"),
        channel=str(info.get("uploader") or info.get("channel") or "Unknown Channel"),
        url=str(info.get("webpage_url") or url),
        duration_seconds=int(info.get("duration") or 0),
        upload_date=str(info.get("upload_date") or ""),
        tags=tags,
        description=str(info.get("description") or ""),
    )

    return DownloadedAudio(metadata=metadata, audio_path=audio_path)
