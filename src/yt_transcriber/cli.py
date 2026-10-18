"""Command-line interface and orchestration for yt-transcriber."""

import argparse
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from yt_transcriber import __version__
from yt_transcriber.downloader import (
    AudioDownloadError,
    download_audio,
    fetch_youtube_captions,
)
from yt_transcriber.formatter import (
    build_initial_prompt,
    build_summary_card,
    format_elapsed_time,
    format_timestamp,
    group_segments_into_paragraphs,
    parse_output_formats,
    render_output,
    sanitize_filename,
)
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
            "Baixa o áudio de vídeos do YouTube e gera transcrições "
            "usando IA local (faster-whisper) ou modo híbrido de legendas."
        ),
    )
    parser.add_argument(
        "url",
        help="URL do vídeo do YouTube para transcrever.",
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


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Execute the CLI workflow and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        output_formats = parse_output_formats(args.format)
    except ValueError as exc:
        print(f"Erro nos parâmetros de formato: {exc}", file=sys.stderr)
        return 2

    quiet: bool = bool(args.quiet)
    show_progress: bool = (
        not quiet and not bool(args.no_progress) and sys.stdout.isatty()
    )

    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    workflow_start = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix="yt_transcriber_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)

        metadata = None
        result = None
        dl_elapsed = 0.0
        tr_elapsed = 0.0
        downloaded = None

        # Hybrid mode: attempt fast YouTube caption extraction first
        if args.hybrid and not args.keep_audio:
            _log_step(
                f"[1/4] Modo híbrido: verificando legendas para {args.url} ...",
                quiet=quiet,
            )
            cap_start = time.perf_counter()
            try:
                metadata, caption_result = fetch_youtube_captions(
                    args.url,
                    preferred_lang=args.lang,
                )
            except AudioDownloadError as exc:
                print(
                    f"{_now_stamp()} Erro ao consultar legendas: {exc}",
                    file=sys.stderr,
                )
                return 1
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
                f"[1/4] Extraindo metadados e baixando áudio: {args.url}",
                quiet=quiet,
            )
            dl_start = time.perf_counter()
            try:
                downloaded = download_audio(
                    args.url,
                    tmp_dir,
                    show_progress=show_progress,
                )
            except AudioDownloadError as exc:
                print(
                    f"{_now_stamp()} Erro ao baixar o áudio: {exc}",
                    file=sys.stderr,
                )
                return 1
            dl_elapsed = time.perf_counter() - dl_start

            metadata = downloaded.metadata
            duration_label = format_timestamp(metadata.duration_seconds)
            dl_time_label = format_elapsed_time(dl_elapsed)
            _log_step(
                f"      Vídeo: '{metadata.title}' ({metadata.channel}) | "
                f"Duração: {duration_label} | Concluído em {dl_time_label}",
                quiet=quiet,
            )

            # Step 2: Load local Whisper model
            _log_step(
                f"[2/4] Carregando modelo Whisper '{args.model}' (CPU int8)...",
                quiet=quiet,
            )
            model_start = time.perf_counter()
            try:
                whisper_model = load_whisper_model(model_name=args.model)
            except TranscriptionError as exc:
                print(
                    f"{_now_stamp()} Erro ao carregar o modelo: {exc}",
                    file=sys.stderr,
                )
                return 1
            model_elapsed = time.perf_counter() - model_start
            _log_step(
                f"      Modelo pronto em {format_elapsed_time(model_elapsed)}",
                quiet=quiet,
            )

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
                return 1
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
        safe_stem = sanitize_filename(metadata.title)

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

        total_elapsed = time.perf_counter() - workflow_start

        if quiet:
            for path_str in saved_paths:
                print(path_str)
        else:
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

    return 0


def main() -> None:
    """Entry point for the yt-transcriber script."""
    sys.exit(run_cli())
