"""Tests for the one-shot Lambda-style GPU runner."""

import json
from collections.abc import Mapping, Sequence

import pytest

from bbdop.lambda_run import (
	Runner,
	build_forecast_command,
	build_parser,
	build_sync_command,
	read_previous_profile,
	restore_profile,
	run_lambda_forecast,
)


def status_runner(payload: Mapping[str, object]) -> Runner:
	"""Make a runner that returns a fixed status JSON.

	Args:
		payload: Status data to return.

	Returns:
		A runner callable.
	"""

	def run(cmd: Sequence[str]) -> str:
		"""Return the status JSON.

		Args:
			cmd: Command line (ignored).

		Returns:
			The JSON text.
		"""
		return json.dumps(payload)

	return run


def test_previous_profile_returned() -> None:
	"""Check that a normal profile is returned."""
	status = {"current": "idle", "units": {"ctgpu": {"running": False, "busy": False}}}
	assert read_previous_profile("gpuctl", status_runner(status)) == "idle"


def test_gaming_refused() -> None:
	"""Check that gaming blocks the run."""
	status = {"current": "gaming", "units": {"gaming": {"running": True, "busy": False}}}
	with pytest.raises(RuntimeError, match="Gaming is active"):
		read_previous_profile("gpuctl", status_runner(status))


def test_busy_unit_refused() -> None:
	"""Check that a busy unit blocks the run."""
	status = {"current": "ctgpu", "units": {"ctgpu": {"running": True, "busy": True}}}
	with pytest.raises(RuntimeError, match="ctgpu"):
		read_previous_profile("gpuctl", status_runner(status))


def test_custom_idle_and_custom_running() -> None:
	"""Check that custom mode maps to idle only when nothing runs."""
	idle = {"current": "custom", "units": {"a": {"running": False, "busy": False}}}
	assert read_previous_profile("gpuctl", status_runner(idle)) == "idle"
	mixed = {"current": "custom", "units": {"a": {"running": True, "busy": False}}}
	with pytest.raises(RuntimeError, match="custom"):
		read_previous_profile("gpuctl", status_runner(mixed))


def make_recorder(status: Mapping[str, object], fail_on: str = "") -> tuple[list[list[str]], Runner]:
	"""Make a runner that records commands.

	Args:
		status: Status data for the gpuctl status call.
		fail_on: Substring that makes a command fail.

	Returns:
		The command log and the runner.
	"""
	log: list[list[str]] = []

	def run(cmd: Sequence[str]) -> str:
		"""Record the command.

		Args:
			cmd: Command line.

		Returns:
			Status JSON for status calls, else empty text.

		Raises:
			RuntimeError: When the command contains fail_on.
		"""
		log.append(list(cmd))
		if fail_on and fail_on in " ".join(cmd):
			raise RuntimeError("fail")
		return json.dumps(status) if "status" in cmd else ""

	return log, run


def test_run_switches_and_restores() -> None:
	"""Check the switch, ssh, and restore order."""
	log, run = make_recorder({"current": "idle", "units": {}})
	args = build_parser().parse_args(["--ct", "101", "--host", "gpu-host", "--steps", "3", "--no-sync-code"])
	run_lambda_forecast(args, run)
	assert log[1] == ["gpuctl", "switch", "bbdop"]
	assert log[2][:2] == ["ssh", "gpu-host"]
	assert "pct exec 101" in log[2][2]
	assert "--gpus 0,1,2,3" in log[2][2]
	assert "--chunk 2" in log[2][2]
	assert log[-1] == ["gpuctl", "switch", "idle"]


def test_run_restores_after_failure() -> None:
	"""Check that restore runs when the forecast fails."""
	log, run = make_recorder({"current": "idle", "units": {}}, fail_on="ssh")
	args = build_parser().parse_args(["--no-sync-code"])
	with pytest.raises(RuntimeError):
		run_lambda_forecast(args, run)
	assert log[-1] == ["gpuctl", "switch", "idle"]


def test_keep_warm_and_already_bbdop() -> None:
	"""Check that no restore runs when keep-warm is set or bbdop was active."""
	log, run = make_recorder({"current": "idle", "units": {}})
	run_lambda_forecast(build_parser().parse_args(["--keep-warm", "--no-sync-code"]), run)
	assert log[-1][0] == "ssh"
	log2, run2 = make_recorder({"current": "bbdop", "units": {}})
	run_lambda_forecast(build_parser().parse_args(["--no-sync-code"]), run2)
	assert [c[0] for c in log2] == ["gpuctl", "ssh"]


def test_restore_profile_retries_poller_lag() -> None:
	"""Check that restore retries when the 2-second switchboard poller lags behind process exit."""
	attempts = 0
	sleeps: list[float] = []

	def flaky_runner(cmd: Sequence[str]) -> str:
		nonlocal attempts
		attempts += 1
		if attempts == 1:
			raise RuntimeError("gpuctl switch idle failed (3): busy")
		return "OK"

	restore_profile("gpuctl", "idle", runner=flaky_runner, sleep=sleeps.append, retries=3, delay_seconds=2.5)
	assert attempts == 2
	assert sleeps == [2.5]


def test_forecast_command_passes_interval_and_obs_root() -> None:
	"""Check that decode interval and observation root reach the container command."""
	args = build_parser().parse_args(["--decode-interval-hours", "1", "--obs-root", "/data/obs/live_x"])
	command = build_forecast_command(args)[2]
	assert "--decode-interval-hours 1" in command
	assert "--obs-root /data/obs/live_x" in command


def test_forecast_command_defaults_to_six_hours_without_obs_root() -> None:
	"""Check the default interval and that no obs root is passed when unset."""
	command = build_forecast_command(build_parser().parse_args([]))[2]
	assert "--decode-interval-hours 6" in command
	assert "--obs-root" not in command


def test_sync_command_streams_tar_into_container() -> None:
	"""Check that the sync command packs the sources and unpacks them inside the container."""
	args = build_parser().parse_args(["--ct", "101", "--host", "gpu-host"])
	cmd = build_sync_command(args, "/repo")
	assert cmd[:2] == ["bash", "-c"]
	assert "cd /repo && tar -cf - src/bbdop/*.py assets/probes/*.npz" in cmd[2]
	assert "pct exec 101 -- tar --no-same-owner -xf - -C /opt/bbdop" in cmd[2]


def test_sync_runs_after_switch_and_before_forecast() -> None:
	"""Check the order: switch, code sync, forecast, restore."""
	log, run = make_recorder({"current": "idle", "units": {}})
	run_lambda_forecast(build_parser().parse_args(["--ct", "101", "--host", "gpu-host", "--sync-code"]), run)
	assert log[1] == ["gpuctl", "switch", "bbdop"]
	assert log[2][0] == "bash"
	assert log[3][:2] == ["ssh", "gpu-host"]
	assert log[-1] == ["gpuctl", "switch", "idle"]


def test_no_sync_code_skips_sync() -> None:
	"""Check that the no-sync flag removes the sync step."""
	log, run = make_recorder({"current": "idle", "units": {}})
	run_lambda_forecast(build_parser().parse_args(["--no-sync-code"]), run)
	assert all(cmd[0] != "bash" for cmd in log)


def test_refused_switch_does_not_restore_over_another_job() -> None:
	"""Leave other services alone if work starts between the status check and the switch."""
	log, run = make_recorder({"current": "h3", "units": {}}, fail_on="switch bbdop")
	with pytest.raises(RuntimeError):
		run_lambda_forecast(build_parser().parse_args([]), run)
	assert log[-1] == ["gpuctl", "switch", "bbdop"]


def test_sync_cannot_hide_missing_assets() -> None:
	"""Report a failed source archive even when the remote extractor succeeds."""
	cmd = build_sync_command(build_parser().parse_args([]), "/repo")
	assert "pipefail" in cmd[2]
	assert "cd /repo" in cmd[2]
