"""I/O boundary for local audio transcription using faster-whisper."""

import os
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from faster_whisper import WhisperModel  # noqa: E402
from tqdm import tqdm  # noqa: E402

from yt_transcriber.formatter import format_timestamp  # noqa: E402
from yt_transcriber.models import TranscriptionResult, TranscriptSegment  # noqa: E402

SUPPORTED_MODELS = (
    "tiny",
    "base",
    "small",
    "medium",
    "large-v3",
    "turbo",
    "large-v3-turbo",
)


class TranscriptionError(RuntimeError):
    """Raised when local Whisper model loading or transcription fails."""


def load_whisper_model(
    model_name: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: int = 4,
) -> WhisperModel:
    """Load and initialize a local faster-whisper model."""
    try:
        return WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
    except Exception as exc:
        raise TranscriptionError(
            f"Failed to load Whisper model '{model_name}': {exc}"
        ) from exc


def transcribe_audio(
    audio_path: Path,
    model_name: str = "small",
    language: str | None = None,
    initial_prompt: str | None = None,
    hotwords: str | None = None,
    device: str = "cpu",
    compute_type: str = "int8",
    cpu_threads: int = 4,
    show_progress: bool = True,
    model: WhisperModel | None = None,
    on_model_loaded: Callable[[], None] | None = None,
) -> TranscriptionResult:
    """Transcribe an audio file locally using faster-whisper with VAD filtering."""
    if not audio_path.exists():
        raise TranscriptionError(f"Audio file not found: {audio_path}")

    try:
        active_model = model or load_whisper_model(
            model_name=model_name,
            device=device,
            compute_type=compute_type,
            cpu_threads=cpu_threads,
        )
        if on_model_loaded is not None:
            on_model_loaded()

        segments_gen, info = active_model.transcribe(
            str(audio_path),
            language=language,
            beam_size=5,
            vad_filter=True,
            initial_prompt=initial_prompt,
            hotwords=hotwords,
            condition_on_previous_text=True,
        )

        total_duration = max(0, int(round(float(info.duration or 0.0))))
        pbar: tqdm[int] | None = None
        last_pos = 0

        if show_progress and total_duration > 0:
            pbar = tqdm(
                total=total_duration,
                unit="s",
                desc="  Áudio processado",
                bar_format=(
                    "{desc}: {percentage:3.0f}%|{bar}| "
                    "{n_fmt}/{total_fmt}s [{elapsed}<{remaining}, {postfix}]"
                ),
                leave=True,
            )
            pbar.set_postfix_str(f"00:00 / {format_timestamp(total_duration)}")

        segments: list[TranscriptSegment] = []
        try:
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
                if pbar is not None:
                    current_pos = min(total_duration, int(round(float(seg.end))))
                    delta = current_pos - last_pos
                    if delta > 0:
                        pbar.update(delta)
                        last_pos = current_pos
                        pbar.set_postfix_str(
                            f"{format_timestamp(current_pos)} / "
                            f"{format_timestamp(total_duration)}"
                        )
            if pbar is not None and last_pos < total_duration:
                pbar.update(total_duration - last_pos)
                pbar.set_postfix_str(
                    f"{format_timestamp(total_duration)} / "
                    f"{format_timestamp(total_duration)}"
                )
        finally:
            if pbar is not None:
                pbar.close()

    except Exception as exc:
        if isinstance(exc, TranscriptionError):
            raise
        raise TranscriptionError(
            f"Failed to transcribe '{audio_path.name}' with model '{model_name}': {exc}"
        ) from exc

    return TranscriptionResult(
        segments=segments,
        language=info.language,
        language_probability=float(info.language_probability),
        model_name=model_name,
    )
