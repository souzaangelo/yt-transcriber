"""Command-line interface and orchestration for yt-transcriber."""

import argparse
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from yt_transcriber import __version__
from yt_transcriber.downloader import AudioDownloadError, download_audio
from yt_transcriber.formatter import render_markdown, sanitize_filename
from yt_transcriber.transcriber import (
    SUPPORTED_MODELS,
    TranscriptionError,
    transcribe_audio,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser with pt-BR user-facing descriptions."""
    parser = argparse.ArgumentParser(
        prog="yt-transcriber",
        description=(
            "Baixa o áudio de vídeos do YouTube e gera transcrições em Markdown "
            "usando IA local (faster-whisper)."
        ),
    )
    parser.add_argument(
        "url",
        help="URL do vídeo do YouTube para transcrever.",
    )
    parser.add_argument(
        "--model",
        "-m",
        default="base",
        choices=SUPPORTED_MODELS,
        help="Tamanho do modelo Whisper local (padrão: base).",
    )
    parser.add_argument(
        "--lang",
        "-l",
        default=None,
        help="Código do idioma (ex.: pt, en). Se omitido, detecta automaticamente.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=Path("output"),
        help="Diretório onde o arquivo Markdown será salvo (padrão: ./output).",
    )
    parser.add_argument(
        "--keep-audio",
        action="store_true",
        help="Mantém o arquivo de áudio baixado no diretório de saída.",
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

    output_dir: Path = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="yt_transcriber_") as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)

        print(f"Baixando áudio do vídeo: {args.url} ...")
        try:
            downloaded = download_audio(args.url, tmp_dir)
        except AudioDownloadError as exc:
            print(f"Erro ao baixar o áudio: {exc}", file=sys.stderr)
            return 1

        metadata = downloaded.metadata
        print(f"Vídeo encontrado: '{metadata.title}' ({metadata.channel})")
        print(
            f"Iniciando transcrição local com o modelo '{args.model}' "
            "(isso pode levar alguns instantes)..."
        )

        try:
            result = transcribe_audio(
                audio_path=downloaded.audio_path,
                model_name=args.model,
                language=args.lang,
            )
        except TranscriptionError as exc:
            print(f"Erro durante a transcrição: {exc}", file=sys.stderr)
            return 1

        markdown_content = render_markdown(metadata, result)
        safe_stem = sanitize_filename(metadata.title)
        markdown_path = output_dir / f"{safe_stem}.md"
        markdown_path.write_text(markdown_content, encoding="utf-8")

        print(f"Transcrição concluída com sucesso: {markdown_path}")

        if args.keep_audio:
            saved_audio_path = output_dir / f"{safe_stem}{downloaded.audio_path.suffix}"
            shutil.copy2(downloaded.audio_path, saved_audio_path)
            print(f"Áudio mantido em: {saved_audio_path}")

    return 0


def main() -> None:
    """Entry point for the yt-transcriber script."""
    sys.exit(run_cli())
