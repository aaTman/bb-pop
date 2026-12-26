"""Tests for the one-shot forecast runner."""

from collections.abc import Sequence

import pytest

from bbdop.gpu_gate import Runner
from bbdop.lambda_run import build_forecast_command, build_parser, build_sync_command, run_lambda_forecast


class RecordingGate:
	"""Gate that writes its calls to a shared log."""

	def __init__(self, log: list[str], fail: bool = False) -> None:
		"""Keep the log.

		Args:
			log: Shared call log.
			fail: Refuse the GPUs in acquire.
		"""
		self.log = log
		self.fail = fail

	def check(self, runner: Runner) -> str:
		"""Log the check."""
		self.log.append("check")
		return "before"

	def acquire(self, previous: str, runner: Runner) -> None:
		"""Log the switch, then fail if asked."""
		self.log.append("acquire")
		if self.fail:
			raise RuntimeError("busy")

	def release(self, previous: str, runner: Runner) -> None:
		"""Log the restored state."""
		self.log.append(f"release {previous}")


def run(options: list[str], *, fail_on: str = "", refuse: bool = False) -> list[str]:
	"""Run a forecast with fake commands.

	Args:
		options: Command-line options.
		fail_on: Program name that fails.
		refuse: Make the gate refuse the GPUs.

	Returns:
		The order of gate calls and program names.
	"""
	log: list[str] = []

	def runner(cmd: Sequence[str]) -> str:
		log.append(cmd[0])
		if cmd[0] == fail_on:
			raise RuntimeError("fail")
		return ""

	args = build_parser().parse_args(options)
	if fail_on or refuse:
		with pytest.raises(RuntimeError):
			run_lambda_forecast(args, runner, RecordingGate(log, refuse))
	else:
		run_lambda_forecast(args, runner, RecordingGate(log))
	return log


def test_run_takes_and_releases_the_gpus() -> None:
	"""Check the order: take the GPUs, copy the code, run, release."""
	assert run(["--sync-code"]) == ["check", "acquire", "bash", "ssh", "release before"]
	assert run(["--no-sync-code"]) == ["check", "acquire", "ssh", "release before"]
	assert run(["--no-sync-code", "--keep-warm"]) == ["check", "acquire", "ssh"]


def test_run_releases_after_failure() -> None:
	"""Release the GPUs when the forecast fails."""
	assert run(["--no-sync-code"], fail_on="ssh")[-1] == "release before"


def test_refused_gpus_are_not_released_over_another_job() -> None:
	"""Leave other jobs alone if one starts between the check and the switch."""
	assert run([], refuse=True) == ["check", "acquire"]


def test_forecast_command_runs_directly_or_in_a_container() -> None:
	"""The command has a container prefix only when the settings give one."""
	direct = build_forecast_command(build_parser().parse_args(["--host", "box"]))
	assert direct[:2] == ["ssh", "box"]
	assert direct[2].startswith("/opt/bbdop/.venv/bin/bbdop-instance --root /srv/bbdop-data forecast")
	assert "--gpus 0,1,2,3" in direct[2]
	assert "--chunk 2" in direct[2]
	inside = build_forecast_command(build_parser().parse_args(["--enter", "docker exec model"]))
	assert inside[2].startswith("docker exec model /opt/bbdop/")


def test_forecast_command_passes_interval_and_obs_root() -> None:
	"""Check that decode interval and observation root reach the command. Both have safe defaults."""
	command = build_forecast_command(
		build_parser().parse_args(["--decode-interval-hours", "1", "--obs-root", "/data/obs/live_x"])
	)[2]
	assert "--decode-interval-hours 1" in command
	assert "--obs-root /data/obs/live_x" in command
	default = build_forecast_command(build_parser().parse_args([]))[2]
	assert "--decode-interval-hours 6" in default
	assert "--obs-root" not in default


def test_sync_command_streams_tar() -> None:
	"""Pack the sources and unpack them. A failed source archive must fail the whole command."""
	cmd = build_sync_command(build_parser().parse_args(["--enter", "docker exec -i model"]), "/repo")
	assert cmd[:2] == ["bash", "-c"]
	assert "pipefail" in cmd[2]
	assert "cd /repo && tar -cf - src/bbdop/*.py assets/probes/*.npz" in cmd[2]
	assert "docker exec -i model tar --no-same-owner -xf - -C /opt/bbdop" in cmd[2]
