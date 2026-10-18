"""Unit tests for CLI orchestration, hybrid fallback, and metadata normalization."""

from pathlib import Path
from typing import Any

import pytest

from yt_transcriber import cli
from yt_transcriber.downloader import AudioDownloadError, _build_video_metadata
from yt_transcriber.models import (
    DownloadedAudio,
    TranscriptionResult,
    TranscriptSegment,
    VideoMetadata,
)
from yt_transcriber.transcriber import TranscriptionError


def _sample_metadata() -> VideoMetadata:
    return VideoMetadata(
        video_id="vid123",
        title="Vídeo de Teste CLI",
        channel="Canal Teste",
        url="https://www.youtube.com/watch?v=vid123",
        duration_seconds=90,
        upload_date="20261018",
        tags=("python", "teste"),
        description="Descrição de teste.",
    )


def _sample_result(model_name: str = "small") -> TranscriptionResult:
    return TranscriptionResult(
        segments=[
            TranscriptSegment(start=0.0, end=4.0, text="Primeira frase de teste."),
            TranscriptSegment(start=4.0, end=8.0, text="Segunda frase de teste."),
        ],
        language="pt",
        language_probability=0.99,
        model_name=model_name,
    )


def test_build_video_metadata_handles_missing_fields() -> None:
    info: dict[str, Any] = {
        "id": None,
        "title": None,
        "uploader": None,
        "channel": "Fallback Channel",
        "webpage_url": None,
        "duration": None,
        "upload_date": None,
        "tags": ["  python ", "", "cli"],
        "description": None,
    }
    meta = _build_video_metadata(info, "https://youtu.be/fallback")
    assert meta.video_id == "unknown"
    assert meta.title == "Untitled Video"
    assert meta.channel == "Fallback Channel"
    assert meta.url == "https://youtu.be/fallback"
    assert meta.duration_seconds == 0
    assert meta.upload_date == ""
    assert meta.tags == ("python", "cli")
    assert meta.description == ""


def test_run_cli_standard_whisper_flow_and_keep_audio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dummy_audio = tmp_path / "source.m4a"
    dummy_audio.write_bytes(b"fake-audio-bytes")

    monkeypatch.setattr(
        cli,
        "download_audio",
        lambda url, out_dir, show_progress=True: DownloadedAudio(
            metadata=_sample_metadata(),
            audio_path=dummy_audio,
        ),
    )
    monkeypatch.setattr(cli, "load_whisper_model", lambda model_name="small": object())
    monkeypatch.setattr(
        cli,
        "transcribe_audio",
        lambda **kwargs: _sample_result(model_name=kwargs.get("model_name", "small")),
    )

    out_dir = tmp_path / "out"
    exit_code = cli.run_cli(
        [
            "https://www.youtube.com/watch?v=vid123",
            "--format",
            "md,txt",
            "--keep-audio",
            "--output-dir",
            str(out_dir),
            "--quiet",
        ]
    )

    assert exit_code == 0
    assert (out_dir / "Vídeo de Teste CLI.md").exists()
    assert (out_dir / "Vídeo de Teste CLI.txt").exists()
    assert (out_dir / "Vídeo de Teste CLI.m4a").exists()


def test_run_cli_hybrid_mode_hits_captions_and_skips_whisper(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        cli,
        "fetch_youtube_captions",
        lambda url, preferred_lang=None: (
            _sample_metadata(),
            _sample_result(model_name="youtube-manual-captions"),
        ),
    )

    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            "Whisper or audio download should not be called on caption hit"
        )

    monkeypatch.setattr(cli, "download_audio", _fail_if_called)
    monkeypatch.setattr(cli, "transcribe_audio", _fail_if_called)

    out_dir = tmp_path / "hybrid_out"
    exit_code = cli.run_cli(
        [
            "https://www.youtube.com/watch?v=vid123",
            "--hybrid",
            "--format",
            "all",
            "--output-dir",
            str(out_dir),
            "--no-progress",
        ]
    )

    assert exit_code == 0
    for ext in ("md", "txt", "json", "srt"):
        assert (out_dir / f"Vídeo de Teste CLI.{ext}").exists()


def test_run_cli_hybrid_mode_falls_back_to_whisper_when_no_captions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    dummy_audio = tmp_path / "source.m4a"
    dummy_audio.write_bytes(b"fake-audio")

    monkeypatch.setattr(
        cli,
        "fetch_youtube_captions",
        lambda url, preferred_lang=None: (_sample_metadata(), None),
    )
    monkeypatch.setattr(
        cli,
        "download_audio",
        lambda url, out_dir, show_progress=True: DownloadedAudio(
            metadata=_sample_metadata(),
            audio_path=dummy_audio,
        ),
    )
    monkeypatch.setattr(cli, "load_whisper_model", lambda model_name="small": object())
    monkeypatch.setattr(
        cli,
        "transcribe_audio",
        lambda **kwargs: _sample_result(model_name="base"),
    )

    out_dir = tmp_path / "fallback_out"
    exit_code = cli.run_cli(
        [
            "https://www.youtube.com/watch?v=vid123",
            "--hybrid",
            "--model",
            "base",
            "--output-dir",
            str(out_dir),
            "--quiet",
        ]
    )

    assert exit_code == 0
    assert (out_dir / "Vídeo de Teste CLI.md").exists()


def test_run_cli_returns_proper_exit_codes_on_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # 1. Invalid format -> exit code 2
    assert cli.run_cli(["https://youtu.be/vid123", "--format", "invalid_fmt"]) == 2

    # 2. Download error -> exit code 1
    def _raise_dl_error(*args: Any, **kwargs: Any) -> Any:
        raise AudioDownloadError("network failure")

    monkeypatch.setattr(cli, "download_audio", _raise_dl_error)
    assert (
        cli.run_cli(
            ["https://youtu.be/vid123", "--output-dir", str(tmp_path), "--quiet"]
        )
        == 1
    )

    # 3. Transcription error -> exit code 1
    dummy_audio = tmp_path / "source.m4a"
    dummy_audio.write_bytes(b"fake")
    monkeypatch.setattr(
        cli,
        "download_audio",
        lambda url, out_dir, show_progress=True: DownloadedAudio(
            metadata=_sample_metadata(),
            audio_path=dummy_audio,
        ),
    )
    monkeypatch.setattr(cli, "load_whisper_model", lambda model_name="small": object())

    def _raise_tr_error(*args: Any, **kwargs: Any) -> Any:
        raise TranscriptionError("model failure")

    monkeypatch.setattr(cli, "transcribe_audio", _raise_tr_error)
    assert (
        cli.run_cli(
            ["https://youtu.be/vid123", "--output-dir", str(tmp_path), "--quiet"]
        )
        == 1
    )
