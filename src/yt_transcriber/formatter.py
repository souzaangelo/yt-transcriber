"""Pure domain functions for formatting timestamps, grouping, and Markdown."""

import re

from yt_transcriber.models import (
    TranscriptionResult,
    TranscriptSegment,
    VideoMetadata,
)


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS when duration reaches 1 hour."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_elapsed_time(seconds: float) -> str:
    """Format an elapsed duration in seconds into a compact human-readable string."""
    clamped = max(0.0, float(seconds))
    if clamped < 60.0:
        return f"{clamped:.1f}s"
    total_seconds = int(round(clamped))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    return f"{minutes}m {secs:02d}s"


def normalize_upload_date(raw_date: str) -> str:
    """Convert YYYYMMDD date strings from yt-dlp into YYYY-MM-DD."""
    cleaned = raw_date.strip()
    if len(cleaned) == 8 and cleaned.isdigit():
        return f"{cleaned[:4]}-{cleaned[4:6]}-{cleaned[6:8]}"
    return cleaned or "Unknown"


def sanitize_filename(title: str, max_length: int = 100) -> str:
    """Sanitize a video title into a safe cross-platform filename stem."""
    # Remove characters invalid on Windows/POSIX filesystems
    sanitized = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title)
    # Collapse whitespace into single spaces and strip leading/trailing dots or spaces
    sanitized = re.sub(r"\s+", " ", sanitized).strip(" .")
    if not sanitized:
        return "transcription"
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length].rstrip(" .")
    return sanitized


def group_segments_into_paragraphs(
    segments: list[TranscriptSegment],
    max_duration_seconds: float = 60.0,
    max_chars: int = 500,
) -> list[TranscriptSegment]:
    """Group fine-grained transcript segments into readable paragraph blocks.

    Starts a new paragraph when the accumulated block reaches `max_duration_seconds`
    or `max_chars` and the previous segment ends with terminal punctuation (., ?, !),
    or unconditionally if adding the next segment exceeds twice the character limit.
    """
    if not segments:
        return []

    paragraphs: list[TranscriptSegment] = []
    current_start: float | None = None
    current_end: float = 0.0
    current_texts: list[str] = []
    current_length: int = 0

    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue

        if current_start is None:
            current_start = seg.start
            current_end = seg.end
            current_texts = [text]
            current_length = len(text)
            continue

        current_duration = current_end - current_start
        projected_length = current_length + 1 + len(text)
        ends_sentence = current_texts[-1].endswith((".", "?", "!"))

        should_split = (
            (current_duration >= max_duration_seconds and ends_sentence)
            or (current_length >= max_chars and ends_sentence)
            or projected_length >= max_chars * 2
        )

        if should_split:
            paragraphs.append(
                TranscriptSegment(
                    start=current_start,
                    end=current_end,
                    text=" ".join(current_texts),
                )
            )
            current_start = seg.start
            current_end = seg.end
            current_texts = [text]
            current_length = len(text)
        else:
            current_end = seg.end
            current_texts.append(text)
            current_length = projected_length

    if current_start is not None and current_texts:
        paragraphs.append(
            TranscriptSegment(
                start=current_start,
                end=current_end,
                text=" ".join(current_texts),
            )
        )

    return paragraphs


def _escape_yaml_string(value: str) -> str:
    """Escape backslashes and double quotes for safe YAML double-quoted scalars."""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def render_markdown(
    metadata: VideoMetadata,
    result: TranscriptionResult,
    max_paragraph_seconds: float = 60.0,
    max_paragraph_chars: int = 500,
) -> str:
    """Render metadata and transcription segments into structured Markdown."""
    formatted_date = normalize_upload_date(metadata.upload_date)
    formatted_duration = format_timestamp(metadata.duration_seconds)
    probability_pct = f"{result.language_probability * 100:.1f}%"

    paragraphs = group_segments_into_paragraphs(
        result.segments,
        max_duration_seconds=max_paragraph_seconds,
        max_chars=max_paragraph_chars,
    )

    lines = [
        "---",
        f"title: {_escape_yaml_string(metadata.title)}",
        f"channel: {_escape_yaml_string(metadata.channel)}",
        f"video_id: {_escape_yaml_string(metadata.video_id)}",
        f"url: {_escape_yaml_string(metadata.url)}",
        f"upload_date: {_escape_yaml_string(formatted_date)}",
        f"duration: {_escape_yaml_string(formatted_duration)}",
        f"language: {_escape_yaml_string(result.language)}",
        f"model: {_escape_yaml_string(result.model_name)}",
        "---",
        "",
        f"# {metadata.title}",
        "",
        f"- **Canal:** {metadata.channel}",
        f"- **URL:** {metadata.url}",
        f"- **Data de publicação:** {formatted_date}",
        f"- **Duração:** {formatted_duration}",
        f"- **Idioma detectado:** {result.language} ({probability_pct})",
        f"- **Modelo Whisper:** {result.model_name}",
        "",
        "## Transcrição",
        "",
    ]

    if not paragraphs:
        lines.append("*(Nenhum conteúdo de fala detectado no áudio.)*")
    else:
        for index, paragraph in enumerate(paragraphs):
            timestamp = format_timestamp(paragraph.start)
            lines.append(f"[{timestamp}] {paragraph.text}")
            if index < len(paragraphs) - 1:
                lines.append("")

    lines.append("")
    return "\n".join(lines)


def build_summary_card(
    metadata: VideoMetadata,
    result: TranscriptionResult,
    paragraph_count: int,
    download_seconds: float,
    transcription_seconds: float,
    total_seconds: float,
    markdown_path: str,
    audio_path: str | None = None,
) -> str:
    """Build a formatted pt-BR terminal summary card with execution metrics."""
    duration_str = format_timestamp(metadata.duration_seconds)
    prob_pct = f"{result.language_probability * 100:.1f}%"
    dl_str = format_elapsed_time(download_seconds)
    tr_str = format_elapsed_time(transcription_seconds)
    tot_str = format_elapsed_time(total_seconds)

    speed_info = ""
    if transcription_seconds > 0 and metadata.duration_seconds > 0:
        speed_factor = metadata.duration_seconds / transcription_seconds
        speed_info = f" ({speed_factor:.1f}x tempo real)"

    border = "=" * 60
    lines = [
        border,
        "RESUMO DA TRANSCRIÇÃO",
        border,
        f"  Vídeo:        {metadata.title}",
        f"  Canal:        {metadata.channel}",
        f"  Duração:      {duration_str}",
        f"  Idioma:       {result.language} ({prob_pct}) | Modelo: {result.model_name}",
        f"  Parágrafos:   {paragraph_count} blocos ({len(result.segments)} segmentos)",
        (
            f"  Tempo total:  {tot_str} "
            f"(download: {dl_str} | transcrição: {tr_str}{speed_info})"
        ),
        f"  Arquivo .md:  {markdown_path}",
    ]
    if audio_path:
        lines.append(f"  Áudio salvo:  {audio_path}")
    lines.append(border)
    return "\n".join(lines)
