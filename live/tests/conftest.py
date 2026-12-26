"""Shared test setup."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def default_site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""Ignore the settings of the machine that runs the tests."""
	monkeypatch.setattr("bbdop.site.SITE_PATH", tmp_path / "no_site.json")
