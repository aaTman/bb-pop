"""Tests for the hourly live forecast."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections.abc import Sequence
from pathlib import Path

from bbdop.gpu_gate import GpuGate, OpenGate, Runner
from bbdop.live_forecast import build_parser, build_stage_obs_command, run_live_forecast, update_latest_symlink


class BusyGate(OpenGate):
	"""Gate that always finds another job."""

	def check(self, runner: Runner) -> str:
		"""Refuse the GPUs."""
		raise RuntimeError("another job uses the GPUs")


def test_staging_sets_the_owner_only_when_asked() -> None:
	"""A container can need another file owner than the SSH user."""
	assert "chown" not in build_stage_obs_command(Path("/obs"), "/r", "h")[2]
	assert "chown -R 5:5 /r" in build_stage_obs_command(Path("/obs"), "/r", "h", "5:5")[2]


def test_update_latest_symlink_points_to_target(tmp_path: Path) -> None:
	"""Symlink latest points to the target forecast directory name."""
	forecasts_dir = tmp_path / "forecasts"
	target_dir = forecasts_dir / "live_20261224T06_conus_96h"
	target_dir.mkdir(parents=True)
	link = update_latest_symlink(forecasts_dir, "live_20261224T06_conus_96h")
	assert link.is_symlink()
	assert link.resolve() == target_dir.resolve()


def test_run_live_forecast_already_completed_returns_status(tmp_path: Path, capsys: object) -> None:
	"""If fields_conus_0.25deg.zarr exists, update latest symlink and exit without GPU work."""
	del capsys
	root = tmp_path / "instance"
	out_dir = root / "forecasts" / "live_20261224T06_conus_96h"
	(out_dir / "fields_conus_0.25deg.zarr").mkdir(parents=True)

	args = build_parser().parse_args(["--root", str(root), "--init", "2026-12-24T06"])
	result = run_live_forecast(
		args,
		obs_builder=lambda *_args, **_kw: (_ for _ in ()).throw(AssertionError("should not build obs")),
		gate=BusyGate(),
	)
	assert result["status"] == "already_completed"
	assert (root / "forecasts" / "latest").resolve() == out_dir.resolve()


def test_run_live_forecast_stages_obs_and_waits_when_gpus_busy(tmp_path: Path) -> None:
	"""Stages live obs on CPU and exits cleanly with waiting_for_gpus when GPUs are busy."""
	root = tmp_path / "instance"
	staged: list[Path] = []

	def fake_obs(target: dt.datetime, obs_dir: Path) -> dict[str, dict[str, dict[str, int]]]:
		assert target == dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)
		(obs_dir / "surface.zarr").mkdir(parents=True)
		staged.append(obs_dir)
		return {"products": {"surface": {"valid_cells": 10, "frames_with_data": 4}}}

	args = build_parser().parse_args(["--root", str(root), "--init", "2026-12-24T06"])
	result = run_live_forecast(args, obs_builder=fake_obs, gate=BusyGate())
	assert len(staged) == 1
	assert result["status"] == "waiting_for_gpus"
	assert "another job" in str(result["reason"])


def test_run_live_forecast_executes_gpu_pipeline_and_updates_latest(tmp_path: Path) -> None:
	"""When GPUs are free, stages obs to the GPU host, runs bbdop-lambda, pulls forecast, updates latest."""
	root = tmp_path / "instance"
	commands: list[list[str]] = []
	lambda_calls: list[argparse.Namespace] = []

	def fake_obs(target: dt.datetime, obs_dir: Path) -> dict[str, dict[str, dict[str, int]]]:
		del target
		(obs_dir / "surface.zarr").mkdir(parents=True)
		return {"products": {"surface": {"valid_cells": 10, "frames_with_data": 4}}}

	def fake_runner(cmd: Sequence[str]) -> str:
		commands.append(list(cmd))
		return ""

	def fake_lambda(lambda_args: argparse.Namespace, runner: Runner, gate: GpuGate) -> str:
		del runner, gate
		lambda_calls.append(lambda_args)
		return "ok"

	args = build_parser().parse_args(["--root", str(root), "--init", "2026-12-24T06"])
	result = run_live_forecast(
		args,
		obs_builder=fake_obs,
		gate=OpenGate(),
		runner=fake_runner,
		lambda_runner=fake_lambda,
	)
	assert result["status"] == "completed"
	assert len(lambda_calls) == 1
	la = lambda_calls[0]
	assert la.model == "bb-dop"
	assert la.steps == 16
	assert la.decode_interval_hours == 1
	assert la.obs_root == "/srv/bbdop-data/obs/live_20261224T06"
	assert la.out == "/srv/bbdop-data/forecasts/live_20261224T06_conus_96h"
	assert la.products == "surface,upper,marine,goes"
	assert len(commands) == 3
	assert "chown" not in commands[0][2]
	assert "fields_conus_0.25deg.zarr" in commands[1][2]
	assert "surface_conus_0.25deg.zarr" in commands[2][2]
	assert (root / "forecasts" / "latest").is_symlink()
	assert json.dumps(result)


def test_run_live_forecast_reruns_when_only_surface_store_exists(tmp_path: Path) -> None:
	"""A cycle with only the surface store is not complete. The run must go on to the GPU check."""
	root = tmp_path / "instance"
	out_dir = root / "forecasts" / "live_20261224T06_conus_96h"
	(out_dir / "surface_conus_0.25deg.zarr").mkdir(parents=True)
	(root / "obs" / "live_20261224T06" / "surface.zarr").mkdir(parents=True)

	args = build_parser().parse_args(["--root", str(root), "--init", "2026-12-24T06"])
	assert run_live_forecast(args, gate=BusyGate())["status"] == "waiting_for_gpus"


def test_incomplete_transfer_keeps_previous_cycle(tmp_path: Path) -> None:
	"""An interrupted transfer must never appear complete on the next run."""
	import pytest

	root = tmp_path / "instance"
	(root / "obs" / "live_20261224T06" / "surface.zarr").mkdir(parents=True)
	previous = root / "forecasts" / "earlier"
	previous.mkdir(parents=True)
	link = update_latest_symlink(previous.parent, previous.name)
	args = build_parser().parse_args(["--root", str(root), "--init", "2026-12-24T06"])

	def fail_transfer(cmd: Sequence[str]) -> str:
		if "surface_conus" in cmd[2]:
			raise RuntimeError("lost connection")
		return ""

	with pytest.raises(RuntimeError, match="lost connection"):
		run_live_forecast(args, runner=fail_transfer, lambda_runner=lambda *_: "")
	assert link.resolve() == previous
	assert not (previous.parent / "live_20261224T06_conus_96h" / "fields_conus_0.25deg.zarr").exists()
