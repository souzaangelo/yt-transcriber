"""Domain data models for video metadata and transcription results."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata extracted from a YouTube video."""

    video_id: str
    title: str
    channel: str
    url: str
    duration_seconds: int
    upload_date: str  # Expected format: YYYY-MM-DD or YYYYMMDD
    tags: tuple[str, ...] = ()
    description: str = ""


@dataclass(frozen=True)
class DownloadedAudio:
    """Result of downloading a YouTube video's audio stream."""

    metadata: VideoMetadata
    audio_path: Path


@dataclass(frozen=True)
class TranscriptSegment:
    """A single timed segment from the transcription engine."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptionResult:
    """Complete transcription output including detected language and segments."""

    segments: list[TranscriptSegment]
    language: str
    language_probability: float
    model_name: str
