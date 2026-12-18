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


def test_run_cli_batch_file_and_playlist_reuses_whisper_model_and_isolates_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    batch_file = tmp_path / "urls.txt"
    batch_file.write_text(
        "# Batch test\nhttps://www.youtube.com/playlist?list=PL123\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        cli,
        "resolve_video_urls",
        lambda url, expand_playlist=True: [
            "https://www.youtube.com/watch?v=ok1",
            "https://www.youtube.com/watch?v=fail2",
            "https://www.youtube.com/watch?v=ok3",
        ],
    )

    dummy_audio = tmp_path / "source.m4a"
    dummy_audio.write_bytes(b"fake")

    def _mock_download(
        url: str, out_dir: Path, show_progress: bool = True
    ) -> DownloadedAudio:
        if "fail2" in url:
            raise AudioDownloadError("video unavailable")
        vid_id = "ok1" if "ok1" in url else "ok3"
        meta = VideoMetadata(
            video_id=vid_id,
            title=f"Título {vid_id}",
            channel="Canal",
            url=url,
            duration_seconds=30,
            upload_date="20261018",
        )
        return DownloadedAudio(metadata=meta, audio_path=dummy_audio)

    model_load_count = 0

    def _mock_load_model(model_name: str = "small") -> object:
        nonlocal model_load_count
        model_load_count += 1
        return object()

    monkeypatch.setattr(cli, "download_audio", _mock_download)
    monkeypatch.setattr(cli, "load_whisper_model", _mock_load_model)
    monkeypatch.setattr(
        cli,
        "transcribe_audio",
        lambda **kwargs: _sample_result(model_name="small"),
    )

    out_dir = tmp_path / "batch_out"
    exit_code = cli.run_cli(
        [
            "--batch-file",
            str(batch_file),
            "--output-dir",
            str(out_dir),
            "--no-progress",
        ]
    )

    # Returns 1 because one item in the batch failed, but the other two succeeded!
    assert exit_code == 1
    assert model_load_count == 1  # Model loaded only once and reused!
    assert (out_dir / "Título ok1.md").exists()
    assert (out_dir / "Título ok3.md").exists()


def test_run_cli_batch_prevents_overwriting_duplicate_video_titles(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        cli,
        "resolve_video_urls",
        lambda url, expand_playlist=True: [
            "https://www.youtube.com/watch?v=dup1",
            "https://www.youtube.com/watch?v=dup2",
        ],
    )
    monkeypatch.setattr(
        cli,
        "fetch_youtube_captions",
        lambda url, preferred_lang=None: (
            VideoMetadata(
                video_id="dup1" if "dup1" in url else "dup2",
                title="Same Title",
                channel="Channel",
                url=url,
                duration_seconds=30,
                upload_date="20261018",
            ),
            _sample_result(model_name="youtube-manual-captions"),
        ),
    )

    out_dir = tmp_path / "dup_out"
    exit_code = cli.run_cli(
        [
            "https://www.youtube.com/playlist?list=PL_DUP",
            "--hybrid",
            "--output-dir",
            str(out_dir),
            "--quiet",
        ]
    )

    assert exit_code == 0
    assert (out_dir / "Same Title.md").exists()
    assert (out_dir / "Same Title [dup2].md").exists()


def test_run_cli_hybrid_with_keep_audio_logs_notice(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    dummy_audio = tmp_path / "source.m4a"
    dummy_audio.write_bytes(b"fake-audio")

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
        lambda **kwargs: _sample_result(model_name="small"),
    )

    out_dir = tmp_path / "keep_hybrid_out"
    exit_code = cli.run_cli(
        [
            "https://www.youtube.com/watch?v=vid123",
            "--hybrid",
            "--keep-audio",
            "--output-dir",
            str(out_dir),
            "--no-progress",
        ]
    )

    assert exit_code == 0
    captured = capsys.readouterr()
    assert "--keep-audio" in captured.out


def test_downloader_rejects_non_youtube_urls(tmp_path: Path) -> None:
    from yt_transcriber.downloader import (
        download_audio,
        fetch_youtube_captions,
        resolve_video_urls,
    )

    with pytest.raises(AudioDownloadError, match="Only YouTube URLs are allowed"):
        resolve_video_urls("https://evil.example.com/playlist?list=123")

    with pytest.raises(AudioDownloadError, match="Only YouTube URLs are allowed"):
        fetch_youtube_captions("http://127.0.0.1:8000/video")

    with pytest.raises(AudioDownloadError, match="Only YouTube URLs are allowed"):
        download_audio("file:///C:/Windows/win.ini", tmp_path)


def test_run_cli_handles_non_cp1252_title_on_windows_console(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import io

    decomposed_title = "Vi\u0301deo com Cafe\u0301 \U0001f680"
    meta = VideoMetadata(
        video_id="enc123",
        title=decomposed_title,
        channel="Canal \u0301 Teste",
        url="https://www.youtube.com/watch?v=enc123",
        duration_seconds=45,
        upload_date="20261018",
    )
    monkeypatch.setattr(
        cli,
        "fetch_youtube_captions",
        lambda url, preferred_lang=None: (
            meta,
            _sample_result(model_name="youtube-manual-captions"),
        ),
    )

    out_buf = io.BytesIO()
    err_buf = io.BytesIO()
    cp1252_stdout = io.TextIOWrapper(out_buf, encoding="cp1252", errors="strict")
    cp1252_stderr = io.TextIOWrapper(err_buf, encoding="cp1252", errors="strict")
    monkeypatch.setattr(cli.sys, "stdout", cp1252_stdout)
    monkeypatch.setattr(cli.sys, "stderr", cp1252_stderr)

    out_dir = tmp_path / "cp1252_out"
    exit_code = cli.run_cli(
        [
            "https://www.youtube.com/watch?v=enc123",
            "--hybrid",
            "--output-dir",
            str(out_dir),
            "--no-progress",
        ]
    )

    cp1252_stdout.flush()
    cp1252_stderr.flush()
    rendered_stdout = out_buf.getvalue().decode("cp1252")

    assert exit_code == 0
    assert "TRANSCRIPTION SUMMARY" in rendered_stdout
    assert len(list(out_dir.glob("*.md"))) == 1


def test_run_cli_batch_records_unexpected_item_exception_in_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        cli,
        "resolve_video_urls",
        lambda url, expand_playlist=True: [
            "https://www.youtube.com/watch?v=ok1",
            "https://www.youtube.com/watch?v=crash2",
            "https://www.youtube.com/watch?v=ok3",
        ],
    )

    def _mock_fetch(
        url: str, preferred_lang: str | None = None
    ) -> tuple[VideoMetadata, TranscriptionResult]:
        if "crash2" in url:
            raise RuntimeError("unexpected encoding crash")
        vid_id = "ok1" if "ok1" in url else "ok3"
        meta = VideoMetadata(
            video_id=vid_id,
            title=f"Video {vid_id}",
            channel="Channel",
            url=url,
            duration_seconds=30,
            upload_date="20261018",
        )
        return meta, _sample_result(model_name="youtube-manual-captions")

    monkeypatch.setattr(cli, "fetch_youtube_captions", _mock_fetch)

    out_dir = tmp_path / "batch_crash_out"
    exit_code = cli.run_cli(
        [
            "https://www.youtube.com/playlist?list=PL_CRASH",
            "--hybrid",
            "--output-dir",
            str(out_dir),
            "--no-progress",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert (out_dir / "Video ok1.md").exists()
    assert (out_dir / "Video ok3.md").exists()
    assert "Failed:       1" in captured.out
    assert (
        "[ERROR] (2/3) https://www.youtube.com/watch?v=crash2 -> "
        "unexpected encoding crash"
    ) in captured.out
