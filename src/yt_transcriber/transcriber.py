"""I/O boundary for local audio transcription using faster-whisper."""

import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from faster_whisper import WhisperModel  # noqa: E402

from yt_transcriber.models import TranscriptionResult, TranscriptSegment  # noqa: E402

SUPPORTED_MODELS = ("tiny", "base", "small", "medium", "large-v3")


class TranscriptionError(RuntimeError):
    """Raised when local Whisper model loading or transcription fails."""


def transcribe_audio(
    audio_path: Path,
    model_name: str = "base",
    language: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: int = 4,
) -> TranscriptionResult:
    """Transcribe an audio file locally using faster-whisper with VAD filtering."""
    if not audio_path.exists():
        raise TranscriptionError(f"Audio file not found: {audio_path}")

    try:
        model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        segments_gen, info = model.transcribe(
            str(audio_path),
            language=language,
            beam_size=5,
            vad_filter=True,
        )

        segments: list[TranscriptSegment] = []
        for seg in segments_gen:
            cleaned_text = seg.text.strip()
            if cleaned_text:
                segments.append(
                    TranscriptSegment(
                        start=float(seg.start),
                        end=float(seg.end),
                        text=cleaned_text,
                    )
                )
    except Exception as exc:
        raise TranscriptionError(
            f"Failed to transcribe '{audio_path.name}' with model '{model_name}': {exc}"
        ) from exc

    return TranscriptionResult(
        segments=segments,
        language=info.language,
        language_probability=float(info.language_probability),
        model_name=model_name,
    )
