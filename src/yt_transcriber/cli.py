"""Command-line interface and orchestration for yt-transcriber."""

import argparse
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from yt_transcriber import __version__
from yt_transcriber.downloader import (
    AudioDownloadError,
    download_audio,
    fetch_youtube_captions,
    resolve_video_urls,
)
from yt_transcriber.formatter import (
    build_batch_summary_card,
    build_initial_prompt,
    build_summary_card,
    format_elapsed_time,
    format_timestamp,
    group_segments_into_paragraphs,
    parse_output_formats,
    parse_url_list,
    render_output,
    resolve_unique_stem,
)
from yt_transcriber.models import BatchItemResult
from yt_transcriber.transcriber import (
    SUPPORTED_MODELS,
    TranscriptionError,
    load_whisper_model,
    transcribe_audio,
)


def _now_stamp() -> str:
    """Return the current local time formatted as [HH:MM:SS]."""
    return datetime.now().strftime("[%H:%M:%S]")


def _log_step(message: str, quiet: bool = False) -> None:
    """Print a timestamped status message unless quiet mode is active."""
    if not quiet:
        print(f"{_now_stamp()} {message}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with pt-BR user-facing descriptions."""
    parser = argparse.ArgumentParser(
        prog="yt-transcriber",
        description=(
            "Baixa o áudio de vídeos ou playlists do YouTube e gera transcrições "
            "usando IA local (faster-whisper) ou modo híbrido de legendas."
        ),
    )
    parser.add_argument(
        "urls",
        nargs="*",
        help="Uma ou mais URLs de vídeos ou playlists do YouTube.",
    )
    parser.add_argument(
        "--batch-file",
        "-b",
        type=Path,
        default=None,
        help="Arquivo de texto contendo uma URL por linha para processamento em lote.",
    )
    parser.add_argument(
        "--no-playlist",
        action="store_true",
        help="Quando uma URL contém vídeo e playlist, processa apenas o vídeo único.",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="small",
        choices=SUPPORTED_MODELS,
        help="Tamanho do modelo Whisper local (padrão: small).",
    )
    parser.add_argument(
        "--lang",
        "-l",
        default=None,
        help="Código do idioma (ex.: pt, en). Se omitido, detecta automaticamente.",
    )
    parser.add_argument(
        "--format",
        "-f",
        default="md",
        help=(
            "Formato(s) de saída separados por vírgula: "
            "md, txt, json, srt ou all (padrão: md)."
        ),
    )
    parser.add_argument(
        "--hybrid",
        action="store_true",
        help=(
            "Tenta extrair legendas existentes do YouTube primeiro; "
            "usa o faster-whisper local apenas como fallback se não houver legenda."
        ),
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Contexto adicional (initial_prompt) para guiar o vocabulário do Whisper.",
    )
    parser.add_argument(
        "--no-auto-prompt",
        action="store_true",
        help="Desativa a injeção automática de título/tags do vídeo no prompt inicial.",
    )
    parser.add_argument(
        "--hotwords",
        default=None,
        help=(
            "Lista de termos/jargões separados por vírgula "
            "para destacar na transcrição."
        ),
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("output"),
        help="Diretório onde os arquivos serão salvos (padrão: ./output).",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Mantém o arquivo de áudio baixado no diretório de saída.",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Oculta barras de progresso e mensagens intermediárias.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Desativa apenas as barras de progresso interativas.",
    )
    parser.add_argument(
        "--version",
        "-v",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def _process_single_video(
    url: str,
    args: argparse.Namespace,
    output_formats: list[str],
    output_dir: Path,
    quiet: bool,
    show_progress: bool,
    shared_model_holder: list[Any],
    is_batch: bool,
    used_stems: set[str] | None = None,
) -> BatchItemResult:
    """Process a single video URL and return a BatchItemResult."""
    video_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="yt_transcriber_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)

        metadata = None
        result = None
        dl_elapsed = 0.0
        tr_elapsed = 0.0
        downloaded = None

        # Hybrid mode: attempt fast YouTube caption extraction first
        if args.hybrid and args.keep_audio:
            _log_step(
                "      Nota: --keep-audio exige download do áudio; "
                "usando transcrição local para este vídeo.",
                quiet=quiet,
            )
        elif args.hybrid and not args.keep_audio:
            _log_step(
                f"[1/4] Modo híbrido: verificando legendas para {url} ...",
                quiet=quiet,
            )
            cap_start = time.perf_counter()
            try:
                metadata, caption_result = fetch_youtube_captions(
                    url,
                    preferred_lang=args.lang,
                )
            except AudioDownloadError as exc:
                msg = f"Erro ao consultar legendas: {exc}"
                print(f"{_now_stamp()} {msg}", file=sys.stderr)
                return BatchItemResult(
                    url=url,
                    success=False,
                    elapsed_seconds=time.perf_counter() - video_start,
                    error_message=str(exc),
                )
            cap_elapsed = time.perf_counter() - cap_start

            if caption_result is not None:
                dl_elapsed = cap_elapsed
                result = caption_result
                duration_label = format_timestamp(metadata.duration_seconds)
                cap_time_label = format_elapsed_time(cap_elapsed)
                _log_step(
                    f"      Vídeo: '{metadata.title}' ({metadata.channel}) | "
                    f"Duração: {duration_label}",
                    quiet=quiet,
                )
                _log_step(
                    f"[2/4] Legenda obtida ({result.model_name}, "
                    f"idioma: {result.language}) em {cap_time_label}! "
                    "Pulando Whisper.",
                    quiet=quiet,
                )
            else:
                _log_step(
                    "      Nenhuma legenda compatível encontrada. "
                    "Iniciando fallback para faster-whisper local...",
                    quiet=quiet,
                )

        if result is None:
            # Step 1: Download audio and extract metadata
            _log_step(
                f"[1/4] Extraindo metadados e baixando áudio: {url}",
                quiet=quiet,
            )
            dl_start = time.perf_counter()
            try:
                downloaded = download_audio(
                    url,
                    tmp_dir,
                    show_progress=show_progress,
                )
            except AudioDownloadError as exc:
                print(
                    f"{_now_stamp()} Erro ao baixar o áudio: {exc}",
                    file=sys.stderr,
                )
                return BatchItemResult(
                    url=url,
                    success=False,
                    elapsed_seconds=time.perf_counter() - video_start,
                    error_message=str(exc),
                )
            dl_elapsed = time.perf_counter() - dl_start

            metadata = downloaded.metadata
            duration_label = format_timestamp(metadata.duration_seconds)
            dl_time_label = format_elapsed_time(dl_elapsed)
            _log_step(
                f"      Vídeo: '{metadata.title}' ({metadata.channel}) | "
                f"Duração: {duration_label} | Concluído em {dl_time_label}",
                quiet=quiet,
            )

            # Step 2: Load local Whisper model (cached across batch items)
            if not shared_model_holder:
                _log_step(
                    f"[2/4] Carregando modelo Whisper '{args.model}' (CPU int8)...",
                    quiet=quiet,
                )
                model_start = time.perf_counter()
                try:
                    loaded_model = load_whisper_model(model_name=args.model)
                except TranscriptionError as exc:
                    print(
                        f"{_now_stamp()} Erro ao carregar o modelo: {exc}",
                        file=sys.stderr,
                    )
                    return BatchItemResult(
                        url=url,
                        success=False,
                        title=metadata.title,
                        elapsed_seconds=time.perf_counter() - video_start,
                        error_message=str(exc),
                    )
                model_elapsed = time.perf_counter() - model_start
                shared_model_holder.append(loaded_model)
                _log_step(
                    f"      Modelo pronto em {format_elapsed_time(model_elapsed)}",
                    quiet=quiet,
                )
            else:
                _log_step(
                    f"[2/4] Reutilizando modelo Whisper '{args.model}' em memória...",
                    quiet=quiet,
                )

            whisper_model = shared_model_holder[0]

            # Build context prompt from video metadata unless disabled
            if args.no_auto_prompt:
                initial_prompt = args.prompt
            else:
                initial_prompt = build_initial_prompt(
                    metadata, custom_prompt=args.prompt
                )

            # Step 3: Transcribe audio with VAD and progress bar
            _log_step(
                f"[3/4] Transcrevendo áudio (duração total: {duration_label})...",
                quiet=quiet,
            )
            tr_start = time.perf_counter()
            try:
                result = transcribe_audio(
                    audio_path=downloaded.audio_path,
                    model_name=args.model,
                    language=args.lang,
                    initial_prompt=initial_prompt,
                    hotwords=args.hotwords,
                    show_progress=show_progress,
                    model=whisper_model,
                )
            except TranscriptionError as exc:
                print(
                    f"{_now_stamp()} Erro durante a transcrição: {exc}",
                    file=sys.stderr,
                )
                return BatchItemResult(
                    url=url,
                    success=False,
                    title=metadata.title,
                    elapsed_seconds=time.perf_counter() - video_start,
                    error_message=str(exc),
                )
            tr_elapsed = time.perf_counter() - tr_start
            _log_step(
                f"      Transcrição concluída em {format_elapsed_time(tr_elapsed)}",
                quiet=quiet,
            )

        assert metadata is not None
        assert result is not None

        # Step 4: Render and save requested output files
        formats_label = ", ".join(f".{fmt}" for fmt in output_formats)
        _log_step(
            f"[4/4] Formatando e salvando arquivo(s) ({formats_label})...",
            quiet=quiet,
        )
        paragraphs = group_segments_into_paragraphs(result.segments)
        active_stems = used_stems if used_stems is not None else set()
        safe_stem = resolve_unique_stem(
            metadata.title,
            metadata.video_id,
            active_stems,
        )

        saved_paths: list[str] = []
        for fmt in output_formats:
            content = render_output(fmt, metadata, result)
            out_path = output_dir / f"{safe_stem}.{fmt}"
            out_path.write_text(content, encoding="utf-8")
            saved_paths.append(str(out_path))

        saved_audio_str: str | None = None
        if args.keep_audio and downloaded is not None:
            saved_audio_path = output_dir / f"{safe_stem}{downloaded.audio_path.suffix}"
            shutil.copy2(downloaded.audio_path, saved_audio_path)
            saved_audio_str = str(saved_audio_path)

        total_elapsed = time.perf_counter() - video_start

        if quiet:
            for path_str in saved_paths:
                print(path_str)
        elif not is_batch:
            print()
            print(
                build_summary_card(
                    metadata=metadata,
                    result=result,
                    paragraph_count=len(paragraphs),
                    download_seconds=dl_elapsed,
                    transcription_seconds=tr_elapsed,
                    total_seconds=total_elapsed,
                    output_paths=saved_paths,
                    audio_path=saved_audio_str,
                )
            )

        return BatchItemResult(
            url=url,
            success=True,
            title=metadata.title,
            output_paths=tuple(saved_paths),
            elapsed_seconds=total_elapsed,
        )


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the CLI workflow and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        output_formats = parse_output_formats(args.format)
    except ValueError as exc:
        print(f"Erro nos parâmetros de formato: {exc}", file=sys.stderr)
        return 2

    raw_urls: list[str] = list(args.urls or [])
    if args.batch_file is not None:
        batch_path: Path = args.batch_file
        if not batch_path.exists():
            print(
                f"Arquivo de lote não encontrado: {batch_path}",
                file=sys.stderr,
            )
            return 2
        file_urls = parse_url_list(batch_path.read_text(encoding="utf-8"))
        for u in file_urls:
            if u not in raw_urls:
                raw_urls.append(u)

    if not raw_urls:
        print(
            "Erro: informe ao menos uma URL ou use --batch-file.",
            file=sys.stderr,
        )
        return 2

    quiet: bool = bool(args.quiet)
    show_progress: bool = (
        not quiet and not bool(args.no_progress) and sys.stdout.isatty()
    )

    # Expand playlists unless --no-playlist was requested
    expanded_urls: list[str] = []
    for raw_url in raw_urls:
        try:
            resolved = resolve_video_urls(
                raw_url,
                expand_playlist=not bool(args.no_playlist),
            )
        except AudioDownloadError as exc:
            print(
                f"{_now_stamp()} Erro ao expandir playlist '{raw_url}': {exc}",
                file=sys.stderr,
            )
            return 1
        if len(resolved) > 1:
            _log_step(
                f"Playlist detectada ({len(resolved)} vídeos): {raw_url}",
                quiet=quiet,
            )
        for video_url in resolved:
            if video_url not in expanded_urls:
                expanded_urls.append(video_url)

    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    is_batch = len(expanded_urls) > 1
    shared_model_holder: list[Any] = []
    used_stems: set[str] = set()
    batch_results: list[BatchItemResult] = []
    batch_start = time.perf_counter()

    for idx, video_url in enumerate(expanded_urls, start=1):
        if is_batch and not quiet:
            print()
            _log_step(
                f"=== Processando vídeo {idx}/{len(expanded_urls)}: {video_url} ===",
                quiet=quiet,
            )
        item_res = _process_single_video(
            url=video_url,
            args=args,
            output_formats=output_formats,
            output_dir=output_dir,
            quiet=quiet,
            show_progress=show_progress,
            shared_model_holder=shared_model_holder,
            is_batch=is_batch,
            used_stems=used_stems,
        )
        batch_results.append(item_res)

    total_batch_elapsed = time.perf_counter() - batch_start

    if is_batch and not quiet:
        print()
        print(build_batch_summary_card(batch_results, total_batch_elapsed))

    any_failed = any(not item.success for item in batch_results)
    return 1 if any_failed else 0


def main() -> None:
    """Entry point for the yt-transcriber script."""
    sys.exit(run_cli())
