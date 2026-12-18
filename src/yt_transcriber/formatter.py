"""Pure domain functions for formatting timestamps, grouping, and output rendering."""

import json
import re
import unicodedata
from urllib.parse import urlparse

from yt_transcriber.models import (
    BatchItemResult,
    TranscriptionResult,
    TranscriptSegment,
    VideoMetadata,
)

SUPPORTED_OUTPUT_FORMATS = ("md", "txt", "json", "srt")

_ALLOWED_YOUTUBE_HOSTS = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }
)


def validate_youtube_url(url: str) -> str:
    """Validate that a URL strictly targets an official YouTube HTTP(S) host."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if (
        parsed.scheme not in ("https", "http")
        or not host
        or host not in _ALLOWED_YOUTUBE_HOSTS
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise ValueError(
            f"Unsupported or untrusted URL '{url}'. Only YouTube URLs are allowed."
        )
    return cleaned


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS or HH:MM:SS when duration reaches 1 hour."""
    total_seconds = max(0, int(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds into SubRip (SRT) timestamp format HH:MM:SS,mmm."""
    clamped = max(0.0, float(seconds))
    total_ms = int(round(clamped * 1000))
    total_seconds, millis = divmod(total_ms, 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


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


_WINDOWS_RESERVED_STEMS = re.compile(
    r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$",
    re.IGNORECASE,
)


def sanitize_filename(title: str, max_length: int = 100) -> str:
    """Sanitize a video title into a safe cross-platform filename stem."""
    # Normalize decomposed combining marks (e.g. U+0301) into canonical NFC form
    normalized = unicodedata.normalize("NFC", title)
    # Remove characters invalid on Windows/POSIX filesystems
    sanitized = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", normalized)
    # Collapse whitespace into single spaces and strip leading/trailing dots or spaces
    sanitized = re.sub(r"\s+", " ", sanitized).strip(" .")
    if not sanitized:
        return "transcription"
    if _WINDOWS_RESERVED_STEMS.match(sanitized):
        sanitized = f"_{sanitized}"
    if len(sanitized) > max_length:
        sanitized = sanitized[:max_length].rstrip(" .")
    return sanitized


def resolve_unique_stem(
    title: str,
    video_id: str,
    used_stems: set[str],
    max_length: int = 100,
) -> str:
    """Resolve a collision-free filename stem across a batch or playlist run."""
    base_stem = sanitize_filename(title, max_length=max_length)
    candidate = base_stem
    if candidate.lower() in used_stems:
        safe_id = sanitize_filename(video_id or "video", max_length=32)
        candidate = f"{base_stem} [{safe_id}]"
    used_stems.add(candidate.lower())
    return candidate


def build_initial_prompt(
    metadata: VideoMetadata,
    custom_prompt: str | None = None,
    max_length: int = 450,
) -> str:
    """Build a concise, language-neutral semantic context prompt for Whisper.

    Strips URLs from the video description and combines title, channel, tags,
    description excerpt, and optional custom user prompt within `max_length`
    characters so Whisper's 224-token prompt window is not overflowed.
    """
    parts: list[str] = []

    if metadata.title and metadata.title != "Untitled Video":
        parts.append(f"{metadata.title.rstrip('.')}.")

    if metadata.channel and metadata.channel != "Unknown Channel":
        parts.append(f"{metadata.channel.rstrip('.')}.")

    if metadata.tags:
        top_tags = ", ".join(metadata.tags[:12])
        parts.append(f"{top_tags.rstrip('.')}.")

    if metadata.description:
        # Remove URLs and collapse whitespace to extract clean semantic context
        clean_desc = re.sub(r"https?://\S+", "", metadata.description)
        clean_desc = re.sub(r"\s+", " ", clean_desc).strip()
        if clean_desc:
            parts.append(f"{clean_desc[:200].rstrip('.')}.")

    if custom_prompt and custom_prompt.strip():
        parts.append(custom_prompt.strip())

    combined = " ".join(parts).strip()
    if len(combined) > max_length:
        combined = combined[:max_length].rstrip(" ,.;:") + "."
    return combined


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


def select_best_subtitle_track(
    subtitles: dict[str, list[dict[str, object]]] | None,
    automatic_captions: dict[str, list[dict[str, object]]] | None,
    preferred_lang: str | None = None,
    video_lang: str | None = None,
) -> tuple[str, str, bool] | None:
    """Select the best available YouTube subtitle track URL (preferring manual json3).

    Prioritizes `preferred_lang` when explicitly provided; otherwise prioritizes
    the video's native language (`*-orig` or `video_lang`) before falling back
    to Portuguese or English, avoiding YouTube auto-translated URLs (`tlang=`)
    that frequently trigger HTTP 429 rate limits.
    """
    subs = subtitles or {}
    auto_subs = automatic_captions or {}

    candidate_langs: list[str] = []
    if preferred_lang:
        candidate_langs.append(preferred_lang)
    else:
        if video_lang:
            base_lang = video_lang.split("-")[0]
            for v_cand in (
                f"{video_lang}-orig",
                f"{base_lang}-orig",
                video_lang,
                base_lang,
            ):
                if v_cand not in candidate_langs:
                    candidate_langs.append(v_cand)
        for fallback in ("pt-orig", "pt", "pt-BR", "en-orig", "en"):
            if fallback not in candidate_langs:
                candidate_langs.append(fallback)
        for key in auto_subs:
            if key.lower().endswith("-orig") and key not in candidate_langs:
                candidate_langs.append(key)

    def _pick_json3_url(formats: list[dict[str, object]]) -> str | None:
        # Prefer non-translated URLs (without 'tlang=') first
        for fmt in formats:
            url = fmt.get("url")
            if (
                fmt.get("ext") == "json3"
                and isinstance(url, str)
                and "tlang=" not in url
            ):
                return url
        for fmt in formats:
            url = fmt.get("url")
            if fmt.get("ext") == "json3" and isinstance(url, str):
                return url
        return None

    def _find_json3_in_dict(
        tracks_by_lang: dict[str, list[dict[str, object]]],
    ) -> tuple[str, str] | None:
        for target in candidate_langs:
            target_lower = target.lower()
            for key, formats in tracks_by_lang.items():
                key_lower = key.lower()
                if key_lower == target_lower or key_lower.startswith(
                    f"{target_lower}-"
                ):
                    picked = _pick_json3_url(formats)
                    if picked is not None:
                        return picked, key
        if not preferred_lang:
            for key, formats in tracks_by_lang.items():
                picked = _pick_json3_url(formats)
                if picked is not None:
                    return picked, key
        return None

    manual_match = _find_json3_in_dict(subs)
    if manual_match is not None:
        return manual_match[0], manual_match[1], False

    auto_match = _find_json3_in_dict(auto_subs)
    if auto_match is not None:
        return auto_match[0], auto_match[1], True

    return None


def parse_youtube_json3_subtitles(raw_json: str) -> list[TranscriptSegment]:
    """Parse YouTube's json3 subtitle payload into clean TranscriptSegment items."""
    try:
        data = json.loads(raw_json)
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    events = data.get("events")
    if not isinstance(events, list):
        return []

    segments: list[TranscriptSegment] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        segs = event.get("segs")
        if not isinstance(segs, list):
            continue

        raw_text = "".join(str(s.get("utf8", "")) for s in segs if isinstance(s, dict))
        cleaned = re.sub(r"\s+", " ", raw_text).strip()
        if not cleaned:
            continue

        start_ms = float(event.get("tStartMs") or 0.0)
        duration_ms = float(event.get("dDurationMs") or 0.0)
        start_sec = round(start_ms / 1000.0, 2)
        end_sec = round((start_ms + max(duration_ms, 1000.0)) / 1000.0, 2)

        # Avoid duplicate consecutive lines common in YouTube rolling auto-captions
        if segments and segments[-1].text == cleaned:
            continue

        # Clamp previous segment's end time so rolling captions don't overlap
        if segments and segments[-1].end > start_sec:
            prev = segments[-1]
            segments[-1] = TranscriptSegment(
                start=prev.start,
                end=max(prev.start, start_sec),
                text=prev.text,
            )

        segments.append(
            TranscriptSegment(
                start=start_sec,
                end=end_sec,
                text=cleaned,
            )
        )

    return segments


def _single_line_text(value: str) -> str:
    """Collapse control characters and newlines into single spaces."""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", value).strip()


def _escape_yaml_string(value: str) -> str:
    """Sanitize control characters and escape quotes for YAML scalars."""
    single_line = _single_line_text(value)
    escaped = single_line.replace("\\", "\\\\").replace('"', '\\"')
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
    clean_title = _single_line_text(metadata.title)
    clean_channel = _single_line_text(metadata.channel)
    clean_url = _single_line_text(metadata.url)

    paragraphs = group_segments_into_paragraphs(
        result.segments,
        max_duration_seconds=max_paragraph_seconds,
        max_chars=max_paragraph_chars,
    )

    lines = [
        "---",
        f"title: {_escape_yaml_string(clean_title)}",
        f"channel: {_escape_yaml_string(clean_channel)}",
        f"video_id: {_escape_yaml_string(metadata.video_id)}",
        f"url: {_escape_yaml_string(clean_url)}",
        f"upload_date: {_escape_yaml_string(formatted_date)}",
        f"duration: {_escape_yaml_string(formatted_duration)}",
        f"language: {_escape_yaml_string(result.language)}",
        f"model: {_escape_yaml_string(result.model_name)}",
        "---",
        "",
        f"# {clean_title}",
        "",
        f"- **Channel:** {clean_channel}",
        f"- **URL:** {clean_url}",
        f"- **Published date:** {formatted_date}",
        f"- **Duration:** {formatted_duration}",
        f"- **Detected language:** {result.language} ({probability_pct})",
        f"- **Whisper model:** {result.model_name}",
        "",
        "## Transcript",
        "",
    ]

    if not paragraphs:
        lines.append("*(No speech content detected in audio.)*")
    else:
        for index, paragraph in enumerate(paragraphs):
            timestamp = format_timestamp(paragraph.start)
            lines.append(f"[{timestamp}] {paragraph.text}")
            if index < len(paragraphs) - 1:
                lines.append("")

    lines.append("")
    return "\n".join(lines)


def render_txt(
    result: TranscriptionResult,
    max_paragraph_seconds: float = 60.0,
    max_paragraph_chars: int = 500,
) -> str:
    """Render transcription segments into continuous plain text paragraphs."""
    paragraphs = group_segments_into_paragraphs(
        result.segments,
        max_duration_seconds=max_paragraph_seconds,
        max_chars=max_paragraph_chars,
    )
    if not paragraphs:
        return ""
    return "\n\n".join(p.text for p in paragraphs) + "\n"


def render_srt(result: TranscriptionResult) -> str:
    """Render fine-grained transcription segments into SubRip (.srt) subtitle format."""
    if not result.segments:
        return ""

    blocks: list[str] = []
    index = 1
    for seg in result.segments:
        text = seg.text.strip()
        if not text:
            continue
        start_ts = format_srt_timestamp(seg.start)
        end_ts = format_srt_timestamp(max(seg.start, seg.end))
        blocks.append(f"{index}\n{start_ts} --> {end_ts}\n{text}")
        index += 1

    if not blocks:
        return ""
    return "\n\n".join(blocks) + "\n"


def render_json(
    metadata: VideoMetadata,
    result: TranscriptionResult,
    max_paragraph_seconds: float = 60.0,
    max_paragraph_chars: int = 500,
) -> str:
    """Render video metadata, paragraphs, and segments as a formatted JSON document."""
    paragraphs = group_segments_into_paragraphs(
        result.segments,
        max_duration_seconds=max_paragraph_seconds,
        max_chars=max_paragraph_chars,
    )
    payload = {
        "metadata": {
            "video_id": metadata.video_id,
            "title": metadata.title,
            "channel": metadata.channel,
            "url": metadata.url,
            "upload_date": normalize_upload_date(metadata.upload_date),
            "duration_seconds": metadata.duration_seconds,
            "duration": format_timestamp(metadata.duration_seconds),
            "tags": list(metadata.tags),
        },
        "transcription": {
            "language": result.language,
            "language_probability": round(result.language_probability, 4),
            "model": result.model_name,
            "paragraphs": [
                {
                    "start": round(p.start, 2),
                    "end": round(p.end, 2),
                    "timestamp": format_timestamp(p.start),
                    "text": p.text,
                }
                for p in paragraphs
            ],
            "segments": [
                {
                    "start": round(s.start, 2),
                    "end": round(s.end, 2),
                    "text": s.text,
                }
                for s in result.segments
            ],
        },
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def render_output(
    fmt: str,
    metadata: VideoMetadata,
    result: TranscriptionResult,
) -> str:
    """Dispatch rendering to the requested format ('md', 'txt', 'json', 'srt')."""
    normalized = fmt.strip().lower()
    if normalized == "md":
        return render_markdown(metadata, result)
    if normalized == "txt":
        return render_txt(result)
    if normalized == "json":
        return render_json(metadata, result)
    if normalized == "srt":
        return render_srt(result)
    raise ValueError(f"Unsupported output format: '{fmt}'")


def parse_output_formats(raw_format: str) -> list[str]:
    """Parse and validate a comma-separated list of output formats (or 'all')."""
    tokens = [t.strip().lower() for t in raw_format.split(",") if t.strip()]
    if not tokens:
        return ["md"]

    resolved: list[str] = []
    for token in tokens:
        if token == "all":
            for fmt in SUPPORTED_OUTPUT_FORMATS:
                if fmt not in resolved:
                    resolved.append(fmt)
        elif token in SUPPORTED_OUTPUT_FORMATS:
            if token not in resolved:
                resolved.append(token)
        else:
            valid_list = ", ".join((*SUPPORTED_OUTPUT_FORMATS, "all"))
            raise ValueError(
                f"Invalid output format '{token}'. Choose from: {valid_list}."
            )
    return resolved


def build_summary_card(
    metadata: VideoMetadata,
    result: TranscriptionResult,
    paragraph_count: int,
    download_seconds: float,
    transcription_seconds: float,
    total_seconds: float,
    markdown_path: str | None = None,
    output_paths: list[str] | None = None,
    audio_path: str | None = None,
) -> str:
    """Build a formatted English terminal summary card with execution metrics."""
    duration_str = format_timestamp(metadata.duration_seconds)
    prob_pct = f"{result.language_probability * 100:.1f}%"
    dl_str = format_elapsed_time(download_seconds)
    tr_str = format_elapsed_time(transcription_seconds)
    tot_str = format_elapsed_time(total_seconds)

    speed_info = ""
    if transcription_seconds > 0 and metadata.duration_seconds > 0:
        speed_factor = metadata.duration_seconds / transcription_seconds
        speed_info = f" ({speed_factor:.1f}x real-time)"

    paths_to_show = list(output_paths or [])
    if not paths_to_show and markdown_path:
        paths_to_show.append(markdown_path)

    border = "=" * 60
    lines = [
        border,
        "TRANSCRIPTION SUMMARY",
        border,
        f"  Video:        {metadata.title}",
        f"  Channel:      {metadata.channel}",
        f"  Duration:     {duration_str}",
        f"  Language:     {result.language} ({prob_pct}) | Model: {result.model_name}",
        f"  Paragraphs:   {paragraph_count} blocks ({len(result.segments)} segments)",
        (
            f"  Total time:   {tot_str} "
            f"(download: {dl_str} | transcription: {tr_str}{speed_info})"
        ),
    ]
    if len(paths_to_show) == 1:
        lines.append(f"  Output:       {paths_to_show[0]}")
    else:
        for idx, path_str in enumerate(paths_to_show, start=1):
            lines.append(f"  Output [{idx}]:   {path_str}")
    if audio_path:
        lines.append(f"  Saved audio:  {audio_path}")
    lines.append(border)
    return "\n".join(lines)


def parse_url_list(raw_text: str) -> list[str]:
    """Parse a multiline text containing URLs, ignoring blank lines and '#' comments."""
    urls: list[str] = []
    for line in raw_text.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        if cleaned not in urls:
            urls.append(cleaned)
    return urls


def extract_playlist_video_urls(
    info: dict[str, object],
    fallback_url: str,
) -> list[str]:
    """Extract individual video URLs from a yt-dlp flat extraction info dictionary."""
    entries = info.get("entries")
    if isinstance(entries, list):
        urls: list[str] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            entry_url = entry.get("url") or entry.get("webpage_url")
            entry_id = entry.get("id")
            resolved: str | None = None
            if isinstance(entry_url, str) and entry_url.strip():
                candidate = entry_url.strip()
                if candidate.startswith("http"):
                    resolved = candidate
                else:
                    resolved = f"https://www.youtube.com/watch?v={candidate}"
            elif isinstance(entry_id, str) and entry_id.strip():
                resolved = f"https://www.youtube.com/watch?v={entry_id.strip()}"

            if resolved and resolved not in urls:
                urls.append(resolved)
        if urls:
            return urls

    webpage_url = info.get("webpage_url")
    if isinstance(webpage_url, str) and webpage_url.strip():
        return [webpage_url.strip()]
    return [fallback_url]


def build_batch_summary_card(
    items: list[BatchItemResult],
    total_seconds: float,
) -> str:
    """Build a consolidated English summary card for a batch or playlist execution."""
    total_count = len(items)
    succeeded = [item for item in items if item.success]
    failed = [item for item in items if not item.success]
    tot_str = format_elapsed_time(total_seconds)

    border = "=" * 60
    lines = [
        border,
        "BATCH / PLAYLIST SUMMARY",
        border,
        f"  Total videos: {total_count}",
        f"  Succeeded:    {len(succeeded)}",
        f"  Failed:       {len(failed)}",
        f"  Total time:   {tot_str}",
        "-" * 60,
    ]
    for idx, item in enumerate(items, start=1):
        dur_str = format_elapsed_time(item.elapsed_seconds)
        if item.success:
            label = item.title or item.url
            lines.append(f"  [OK]    ({idx}/{total_count}) {label} ({dur_str})")
        else:
            err = item.error_message or "Unknown error"
            lines.append(f"  [ERROR] ({idx}/{total_count}) {item.url} -> {err}")
    lines.append(border)
    return "\n".join(lines)
