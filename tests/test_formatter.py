"""Unit tests for pure formatting and grouping domain functions."""

from yt_transcriber.formatter import (
    format_timestamp,
    group_segments_into_paragraphs,
    normalize_upload_date,
    render_markdown,
    sanitize_filename,
)
from yt_transcriber.models import (
    TranscriptionResult,
    TranscriptSegment,
    VideoMetadata,
)


def test_format_timestamp_under_one_hour() -> None:
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(65.9) == "01:05"
    assert format_timestamp(3599) == "59:59"


def test_format_timestamp_over_one_hour() -> None:
    assert format_timestamp(3600) == "01:00:00"
    assert format_timestamp(3661) == "01:01:01"


def test_format_timestamp_negative_clamped_to_zero() -> None:
    assert format_timestamp(-10.5) == "00:00"


def test_normalize_upload_date() -> None:
    assert normalize_upload_date("20261018") == "2026-10-18"
    assert normalize_upload_date("2026-10-18") == "2026-10-18"
    assert normalize_upload_date("   ") == "Unknown"


def test_sanitize_filename_removes_invalid_chars_and_truncates() -> None:
    raw = '  Como programar em Python: Guia <2026>? "Parte 1/2" | *Completo*...  '
    assert (
        sanitize_filename(raw) == "Como programar em Python Guia 2026 Parte 12 Completo"
    )
    assert sanitize_filename("???***") == "transcription"
    assert len(sanitize_filename("a" * 150, max_length=50)) == 50


def test_group_segments_into_paragraphs_merges_and_splits_on_punctuation() -> None:
    segments = [
        TranscriptSegment(start=0.0, end=10.0, text="Olá pessoal, tudo bem?"),
        TranscriptSegment(start=10.0, end=25.0, text="Hoje vamos falar sobre Python."),
        TranscriptSegment(
            start=25.0,
            end=65.0,
            text="Este segmento passa de 60 segundos e termina frase.",
        ),
        TranscriptSegment(start=65.0, end=75.0, text="Novo parágrafo começa aqui."),
    ]

    paragraphs = group_segments_into_paragraphs(
        segments, max_duration_seconds=60.0, max_chars=500
    )

    assert len(paragraphs) == 2
    assert paragraphs[0].start == 0.0
    assert paragraphs[0].end == 65.0
    assert paragraphs[0].text == (
        "Olá pessoal, tudo bem? Hoje vamos falar sobre Python. "
        "Este segmento passa de 60 segundos e termina frase."
    )
    assert paragraphs[1].start == 65.0
    assert paragraphs[1].text == "Novo parágrafo começa aqui."


def test_group_segments_into_paragraphs_empty_input() -> None:
    assert group_segments_into_paragraphs([]) == []


def test_render_markdown_includes_frontmatter_and_paragraphs() -> None:
    metadata = VideoMetadata(
        video_id="abc123xyz",
        title='Aula de "Python" & IA',
        channel="Canal Dev",
        url="https://www.youtube.com/watch?v=abc123xyz",
        duration_seconds=125,
        upload_date="20261018",
    )
    result = TranscriptionResult(
        segments=[
            TranscriptSegment(start=0.0, end=5.0, text="Bem-vindos à aula."),
            TranscriptSegment(start=5.0, end=12.0, text="Vamos começar o código."),
        ],
        language="pt",
        language_probability=0.984,
        model_name="base",
    )

    md = render_markdown(metadata, result)

    assert 'title: "Aula de \\"Python\\" & IA"' in md
    assert 'upload_date: "2026-10-18"' in md
    assert 'duration: "02:05"' in md
    assert "- **Idioma detectado:** pt (98.4%)" in md
    assert "[00:00] Bem-vindos à aula. Vamos começar o código." in md
