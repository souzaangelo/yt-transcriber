"""Smoke tests for package metadata."""

import tomllib
from pathlib import Path

from yt_transcriber import __version__


def test_version() -> None:
    pyproject_path = Path(__file__).resolve().parents[1] / "pyproject.toml"
    with pyproject_path.open("rb") as fh:
        pyproject_data = tomllib.load(fh)
    assert __version__ == "0.7.0"
    assert __version__ == pyproject_data["project"]["version"]
