"""YouTube audio downloader and local AI transcriber."""

__version__ = "0.1.0"


def main() -> None:
    """Entry point for the yt-transcriber script."""
    from yt_transcriber.cli import main as cli_main

    cli_main()


__all__ = ["__version__", "main"]
