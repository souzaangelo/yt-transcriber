"""Unit tests for pure formatting and grouping domain functions."""

from yt_transcriber.formatter import (
    build_initial_prompt,
    build_summary_card,
    format_elapsed_time,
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


def test_format_elapsed_time() -> None:
    assert format_elapsed_time(3.42) == "3.4s"
    assert format_elapsed_time(125.0) == "2m 05s"
    assert format_elapsed_time(3665.0) == "1h 01m 05s"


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


def test_build_initial_prompt_includes_metadata_and_strips_urls() -> None:
    metadata = VideoMetadata(
        video_id="kIIfOJ5uM_o",
        title="COMO CRIAR UM CANAL DARK DO ZERO EM 2026",
        channel="Nerds de Negócios",
        url="https://www.youtube.com/watch?v=kIIfOJ5uM_o",
        duration_seconds=1106,
        upload_date="20260731",
        tags=("canal dark", "youtube", "monetização"),
        description="Aprenda tudo em https://exemplo.com/curso sobre The Boys e RPM.",
    )

    prompt = build_initial_prompt(metadata, custom_prompt="Glossário: thumb, outlier.")

    assert "COMO CRIAR UM CANAL DARK DO ZERO EM 2026" in prompt
    assert "Nerds de Negócios" in prompt
    assert "canal dark, youtube, monetização" in prompt
    assert "https://exemplo.com/curso" not in prompt
    assert "sobre The Boys e RPM." in prompt
    assert "Glossário: thumb, outlier." in prompt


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


def test_build_summary_card_includes_metrics_and_paths() -> None:
    metadata = VideoMetadata(
        video_id="abc123xyz",
        title="Vídeo de Teste",
        channel="Canal Dev",
        url="https://www.youtube.com/watch?v=abc123xyz",
        duration_seconds=200,
        upload_date="20261018",
    )
    result = TranscriptionResult(
        segments=[
            TranscriptSegment(start=0.0, end=10.0, text="Segmento 1."),
            TranscriptSegment(start=10.0, end=20.0, text="Segmento 2."),
        ],
        language="pt",
        language_probability=0.99,
        model_name="base",
    )

    card = build_summary_card(
        metadata=metadata,
        result=result,
        paragraph_count=1,
        download_seconds=2.5,
        transcription_seconds=100.0,
        total_seconds=103.0,
        markdown_path="D:/output/Vídeo de Teste.md",
        audio_path="D:/output/Vídeo de Teste.m4a",
    )

    assert "RESUMO DA TRANSCRIÇÃO" in card
    assert "Vídeo de Teste" in card
    assert "03:20" in card
    assert "pt (99.0%) | Modelo: base" in card
    assert "1 blocos (2 segmentos)" in card
    assert "(2.0x tempo real)" in card
    assert "D:/output/Vídeo de Teste.md" in card
    assert "D:/output/Vídeo de Teste.m4a" in card
