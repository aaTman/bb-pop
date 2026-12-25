"""Tests for the bbdop-instance CLI status command."""

import json
from pathlib import Path

import pytest

from bbdop.cli import build_parser, main


def test_cli_status_outputs_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
	"""Check that the status subcommand prints valid JSON for an empty instance root.

	Args:
		tmp_path: Temporary directory fixture from pytest.
		capsys: Standard output capture fixture from pytest.
	"""
	rc = main(["--root", str(tmp_path / "inst"), "status"])
	assert rc == 0
	payload = json.loads(capsys.readouterr().out)
	assert payload["weights"] == {"bb-dop": False, "bb-pop": False}
	assert payload["demo_products"] == []


def test_forecast_parser_accepts_interval_and_obs_root() -> None:
	"""Check the new forecast options and their defaults."""
	parser = build_parser()
	default = parser.parse_args(["forecast"])
	assert default.decode_interval_hours == 6
	assert default.obs_root is None
	args = parser.parse_args(["forecast", "--decode-interval-hours", "1", "--obs-root", "/data/obs/live_x"])
	assert args.decode_interval_hours == 1
	assert args.obs_root == Path("/data/obs/live_x")
