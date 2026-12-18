"""Unit tests for pure formatting and grouping domain functions."""

import json

import pytest

from yt_transcriber.formatter import (
    build_batch_summary_card,
    build_initial_prompt,
    build_summary_card,
    extract_playlist_video_urls,
    format_elapsed_time,
    format_srt_timestamp,
    format_timestamp,
    group_segments_into_paragraphs,
    normalize_upload_date,
    parse_output_formats,
    parse_url_list,
    parse_youtube_json3_subtitles,
    render_json,
    render_markdown,
    render_output,
    render_srt,
    render_txt,
    sanitize_filename,
    select_best_subtitle_track,
)
from yt_transcriber.models import (
    BatchItemResult,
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


def test_format_srt_timestamp() -> None:
    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(65.432) == "00:01:05,432"
    assert format_srt_timestamp(3661.05) == "01:01:01,050"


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
    # Ensure no language-specific labels are injected into Whisper's prompt
    assert "Título:" not in prompt
    assert "Canal:" not in prompt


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
    assert "- **Detected language:** pt (98.4%)" in md
    assert "## Transcript" in md
    assert "[00:00] Bem-vindos à aula. Vamos começar o código." in md


def test_render_txt_srt_and_json_formats() -> None:
    metadata = VideoMetadata(
        video_id="abc123xyz",
        title="Vídeo de Teste",
        channel="Canal Dev",
        url="https://www.youtube.com/watch?v=abc123xyz",
        duration_seconds=12,
        upload_date="20261018",
        tags=("python", "ia"),
    )
    result = TranscriptionResult(
        segments=[
            TranscriptSegment(start=0.0, end=5.5, text="Bem-vindos à aula."),
            TranscriptSegment(start=5.5, end=12.0, text="Vamos começar o código."),
        ],
        language="pt",
        language_probability=0.984,
        model_name="small",
    )

    txt = render_txt(result)
    assert txt == "Bem-vindos à aula. Vamos começar o código.\n"

    srt = render_srt(result)
    assert "1\n00:00:00,000 --> 00:00:05,500\nBem-vindos à aula." in srt
    assert "2\n00:00:05,500 --> 00:00:12,000\nVamos começar o código." in srt

    raw_json = render_json(metadata, result)
    parsed = json.loads(raw_json)
    assert parsed["metadata"]["video_id"] == "abc123xyz"
    assert parsed["metadata"]["tags"] == ["python", "ia"]
    assert parsed["transcription"]["model"] == "small"
    assert len(parsed["transcription"]["segments"]) == 2
    assert len(parsed["transcription"]["paragraphs"]) == 1

    assert render_output("txt", metadata, result) == txt
    assert render_output("srt", metadata, result) == srt


def test_parse_output_formats_valid_and_invalid() -> None:
    assert parse_output_formats("md") == ["md"]
    assert parse_output_formats("md, txt, json") == ["md", "txt", "json"]
    assert parse_output_formats("all") == ["md", "txt", "json", "srt"]
    with pytest.raises(ValueError, match="Invalid output format"):
        parse_output_formats("md,pdf")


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
        output_paths=["D:/output/Vídeo de Teste.md", "D:/output/Vídeo de Teste.json"],
        audio_path="D:/output/Vídeo de Teste.m4a",
    )

    assert "TRANSCRIPTION SUMMARY" in card
    assert "Vídeo de Teste" in card
    assert "03:20" in card
    assert "pt (99.0%) | Model: base" in card
    assert "1 blocks (2 segments)" in card
    assert "(2.0x real-time)" in card
    assert "Output [1]:   D:/output/Vídeo de Teste.md" in card
    assert "Output [2]:   D:/output/Vídeo de Teste.json" in card
    assert "D:/output/Vídeo de Teste.m4a" in card


def test_select_best_subtitle_track_prefers_manual_over_auto() -> None:
    subtitles = {
        "pt-BR": [
            {"ext": "vtt", "url": "https://yt/sub.vtt"},
            {"ext": "json3", "url": "https://yt/manual_pt.json3"},
        ]
    }
    auto_captions = {
        "pt": [{"ext": "json3", "url": "https://yt/auto_pt.json3"}],
    }

    selected = select_best_subtitle_track(
        subtitles=subtitles,
        automatic_captions=auto_captions,
        preferred_lang="pt",
    )
    assert selected == ("https://yt/manual_pt.json3", "pt-BR", False)

    auto_selected = select_best_subtitle_track(
        subtitles={},
        automatic_captions=auto_captions,
        preferred_lang="pt",
    )
    assert auto_selected == ("https://yt/auto_pt.json3", "pt", True)

    assert select_best_subtitle_track({}, {}, preferred_lang="es") is None


def test_parse_youtube_json3_subtitles_cleans_and_clamps_overlaps() -> None:
    payload = {
        "events": [
            {
                "tStartMs": 0,
                "dDurationMs": 5000,
                "segs": [
                    {"utf8": "Olá "},
                    {"utf8": "pessoal,\n"},
                    {"utf8": "tudo bem?"},
                ],
            },
            {
                "tStartMs": 3500,
                "dDurationMs": 4000,
                "segs": [{"utf8": "Hoje vamos falar de Python."}],
            },
            {
                "tStartMs": 7500,
                "dDurationMs": 2000,
                "segs": [{"utf8": "   "}],
            },
        ]
    }

    segments = parse_youtube_json3_subtitles(json.dumps(payload))
    assert len(segments) == 2
    assert segments[0].start == 0.0
    assert segments[0].end == 3.5  # Clamped to start of next segment
    assert segments[0].text == "Olá pessoal, tudo bem?"
    assert segments[1].start == 3.5
    assert segments[1].end == 7.5
    assert segments[1].text == "Hoje vamos falar de Python."


def test_group_segments_into_paragraphs_splits_long_unpunctuated_text() -> None:
    """Auto-captions lack punctuation; ensure hard character limit splits blocks."""
    segments = [
        TranscriptSegment(start=0.0, end=10.0, text="a" * 60),
        TranscriptSegment(start=10.0, end=20.0, text="b" * 60),
        TranscriptSegment(start=20.0, end=30.0, text="c" * 60),
    ]
    # Twice max_chars (100) forces a split when adding the second 60-char segment
    paragraphs = group_segments_into_paragraphs(
        segments, max_duration_seconds=60.0, max_chars=50
    )
    assert len(paragraphs) == 3
    assert paragraphs[0].text == "a" * 60
    assert paragraphs[1].text == "b" * 60
    assert paragraphs[2].text == "c" * 60


def test_build_initial_prompt_truncates_when_exceeding_max_length() -> None:
    metadata = VideoMetadata(
        video_id="xyz",
        title="Título Longo " * 10,
        channel="Canal",
        url="https://youtu.be/xyz",
        duration_seconds=60,
        upload_date="20261018",
        tags=("tag1", "tag2", "tag3"),
        description="Descrição extensa " * 30,
    )
    prompt = build_initial_prompt(metadata, max_length=120)
    assert len(prompt) <= 121
    assert prompt.endswith(".")


def test_render_outputs_with_empty_segments() -> None:
    metadata = VideoMetadata(
        video_id="empty1",
        title="Vídeo Instrumental",
        channel="Canal Música",
        url="https://youtu.be/empty1",
        duration_seconds=60,
        upload_date="20261018",
    )
    empty_result = TranscriptionResult(
        segments=[],
        language="pt",
        language_probability=0.5,
        model_name="small",
    )

    md = render_markdown(metadata, empty_result)
    assert "*(No speech content detected in audio.)*" in md
    assert render_txt(empty_result) == ""
    assert render_srt(empty_result) == ""

    parsed_json = json.loads(render_json(metadata, empty_result))
    assert parsed_json["transcription"]["paragraphs"] == []
    assert parsed_json["transcription"]["segments"] == []

    with pytest.raises(ValueError, match="Unsupported output format"):
        render_output("xml", metadata, empty_result)


def test_parse_youtube_json3_subtitles_deduplicates_consecutive_lines() -> None:
    payload = {
        "events": [
            {"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "Mesma linha"}]},
            {"tStartMs": 2000, "dDurationMs": 2000, "segs": [{"utf8": "Mesma linha"}]},
            {"tStartMs": 4000, "dDurationMs": 2000, "segs": [{"utf8": "Outra linha"}]},
        ]
    }
    segments = parse_youtube_json3_subtitles(json.dumps(payload))
    assert len(segments) == 2
    assert segments[0].text == "Mesma linha"
    assert segments[1].text == "Outra linha"
    assert parse_youtube_json3_subtitles("{}") == []


def test_parse_url_list_ignores_comments_and_deduplicates() -> None:
    raw = """
    # Lista de vídeos
    https://www.youtube.com/watch?v=vid1

    https://www.youtube.com/watch?v=vid2
    https://www.youtube.com/watch?v=vid1
    """
    assert parse_url_list(raw) == [
        "https://www.youtube.com/watch?v=vid1",
        "https://www.youtube.com/watch?v=vid2",
    ]


def test_extract_playlist_video_urls_handles_entries_and_single_video() -> None:
    playlist_info: dict[str, object] = {
        "entries": [
            {"id": "abc111", "url": "https://www.youtube.com/watch?v=abc111"},
            {"id": "def222"},
            None,
        ]
    }
    assert extract_playlist_video_urls(
        playlist_info, fallback_url="https://yt/list"
    ) == [
        "https://www.youtube.com/watch?v=abc111",
        "https://www.youtube.com/watch?v=def222",
    ]

    single_info: dict[str, object] = {"webpage_url": "https://youtu.be/xyz999"}
    assert extract_playlist_video_urls(
        single_info, fallback_url="https://yt/fallback"
    ) == ["https://youtu.be/xyz999"]


def test_build_batch_summary_card_formats_success_and_failure() -> None:
    items = [
        BatchItemResult(
            url="https://youtu.be/v1",
            success=True,
            title="Vídeo 1",
            output_paths=("D:/out/Vídeo 1.md",),
            elapsed_seconds=5.2,
        ),
        BatchItemResult(
            url="https://youtu.be/v2",
            success=False,
            elapsed_seconds=1.1,
            error_message="Private video",
        ),
    ]
    card = build_batch_summary_card(items, total_seconds=6.3)
    assert "BATCH / PLAYLIST SUMMARY" in card
    assert "Total videos: 2" in card
    assert "Succeeded:    1" in card
    assert "Failed:       1" in card
    assert "[OK]    (1/2) Vídeo 1 (5.2s)" in card
    assert "[ERROR] (2/2) https://youtu.be/v2 -> Private video" in card


def test_sanitize_filename_guards_windows_reserved_names() -> None:
    assert sanitize_filename("CON") == "_CON"
    assert sanitize_filename("  aux  ") == "_aux"
    assert sanitize_filename("com1") == "_com1"
    assert sanitize_filename("LPT9") == "_LPT9"
    # Non-reserved prefixes remain untouched
    assert sanitize_filename("CONSOLE") == "CONSOLE"


def test_resolve_unique_stem_disambiguates_duplicate_titles() -> None:
    from yt_transcriber.formatter import resolve_unique_stem

    used: set[str] = set()
    first = resolve_unique_stem("Aula 01", "vidA", used)
    second = resolve_unique_stem("Aula 01", "vidB", used)
    third = resolve_unique_stem("aula 01", "vidC", used)

    assert first == "Aula 01"
    assert second == "Aula 01 [vidB]"
    assert third == "aula 01 [vidC]"


def test_parse_youtube_json3_subtitles_handles_malformed_json() -> None:
    assert parse_youtube_json3_subtitles("<html>429 Too Many Requests</html>") == []
    assert parse_youtube_json3_subtitles("[]") == []
    assert parse_youtube_json3_subtitles("null") == []


def test_validate_youtube_url_accepts_official_hosts_and_rejects_untrusted() -> None:
    from yt_transcriber.formatter import validate_youtube_url

    assert (
        validate_youtube_url("https://www.youtube.com/watch?v=abc123")
        == "https://www.youtube.com/watch?v=abc123"
    )
    assert validate_youtube_url("https://youtu.be/abc123") == "https://youtu.be/abc123"
    assert (
        validate_youtube_url("https://music.youtube.com/watch?v=abc123")
        == "https://music.youtube.com/watch?v=abc123"
    )

    for malicious_url in (
        "http://127.0.0.1:8080/internal",
        "https://evil.example.com/watch?v=abc123",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "https://user:pass@www.youtube.com/watch?v=abc123",
        "https://youtube.com.evil.com/watch?v=abc123",
    ):
        with pytest.raises(ValueError, match="Only YouTube URLs are allowed"):
            validate_youtube_url(malicious_url)


def test_render_markdown_strips_newlines_in_yaml_frontmatter() -> None:
    metadata = VideoMetadata(
        video_id="vid1",
        title="Malicious Title\ninjected_key: true",
        channel="Channel\r\nName",
        url="https://youtu.be/vid1",
        duration_seconds=10,
        upload_date="20261018",
    )
    result = TranscriptionResult(
        segments=[],
        language="en",
        language_probability=1.0,
        model_name="small",
    )
    md = render_markdown(metadata, result)
    assert 'title: "Malicious Title injected_key: true"' in md
    assert 'channel: "Channel Name"' in md
    assert "\ninjected_key:" not in md


def test_sanitize_filename_normalizes_combining_characters() -> None:
    # Decomposed NFD combining acute accent (U+0301) should normalize to NFC
    decomposed = "Cafe\u0301 com Aca\u0303o"
    result = sanitize_filename(decomposed)
    assert result == "Café com Acão"
    assert "\u0301" not in result
