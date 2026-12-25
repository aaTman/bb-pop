"""One-shot GPU forecast runner: switch the GPUs to the model container, run, then restore the old profile."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from bbdop.site import load_site

Runner = Callable[[Sequence[str]], str]
REPO_ROOT = Path(__file__).resolve().parents[2]


def run_command(cmd: Sequence[str]) -> str:
	"""Run a command and return its standard output.

	Args:
		cmd: Command and arguments.

	Returns:
		The standard output text.

	Raises:
		RuntimeError: If the command exits with a non-zero code.
	"""
	result = subprocess.run(cmd, capture_output=True, text=True, check=False)
	if result.returncode != 0:
		detail = (result.stderr or result.stdout).strip()
		raise RuntimeError(f"{shlex.join(cmd)} failed ({result.returncode}): {detail}")
	return result.stdout


def read_previous_profile(gpuctl_bin: str = "gpuctl", runner: Runner = run_command) -> str:
	"""Read the current GPU profile and check that a switch is safe.

	Args:
		gpuctl_bin: Name or path of the gpuctl tool.
		runner: Function that runs a command and returns its output.

	Returns:
		The profile name to restore after the run.

	Raises:
		RuntimeError: If gaming is active, a unit is busy, or the custom mode is mixed.
	"""
	status = json.loads(runner([gpuctl_bin, "status", "--json"]))
	current: str = status["current"]
	units: dict[str, dict[str, bool]] = status.get("units", {})
	if current == "gaming" or units.get("gaming", {}).get("running"):
		raise RuntimeError("Gaming is active; refusing to switch GPUs.")
	busy = sorted(name for name, unit in units.items() if unit.get("running") and unit.get("busy"))
	if busy:
		raise RuntimeError(f"GPU units are busy: {', '.join(busy)}. Refusing to switch.")
	if current != "custom":
		return current
	if any(unit.get("running") for unit in units.values()):
		raise RuntimeError("Profile is custom mixed mode. Switch from custom mode first so restoration is clear.")
	return "idle"


def build_parser() -> argparse.ArgumentParser:
	"""Construct the argument parser for bbdop-lambda.

	Returns:
		Configured ArgumentParser.
	"""
	site = load_site()
	p = argparse.ArgumentParser(
		prog="bbdop-lambda", description="Run a one-shot multi-GPU forecast in the model container."
	)
	p.add_argument("--ct", type=int, default=site.container, help="Container ID that runs the forecast.")
	p.add_argument("--host", default=site.ssh_host, help="SSH host of the Proxmox node.")
	p.add_argument("--data-root", default="/data", help="Instance root inside the container.")
	p.add_argument("--gpuctl", default="gpuctl", help="Name or path of the gpuctl tool.")
	p.add_argument("--keep-warm", action="store_true", help="Do not restore the previous profile at the end.")
	p.add_argument("--model", default="bb-pop", help="Model variant to run.")
	p.add_argument("--init", default="2026-08-07T00", help="Initialization time.")
	p.add_argument("--steps", type=int, default=2, help="Number of 6-hour steps.")
	p.add_argument("--members", type=int, default=4, help="Number of ensemble members.")
	p.add_argument("--seed", type=int, default=0, help="Random seed for ensemble noise.")
	p.add_argument("--products", default="surface,upper", help="Comma-separated products to decode.")
	p.add_argument("--region", choices=("global", "conus"), default="global", help="Spatial output domain.")
	p.add_argument("--resolution", type=float, default=0.25, help="Regional grid resolution in degrees.")
	p.add_argument("--gpus", default="0,1,2,3", help="GPU indices inside the container.")
	p.add_argument("--chunk", type=int, default=2, help="Members decoded together per GPU.")
	p.add_argument("--out", default=None, help="Output directory inside the container.")
	p.add_argument("--decode-interval-hours", type=int, default=6, help="Spacing of CONUS output times in hours.")
	p.add_argument("--obs-root", default=None, help="Observation stores directory inside the container.")
	p.add_argument(
		"--sync-code",
		action=argparse.BooleanOptionalAction,
		default=REPO_ROOT.joinpath("src", "bbdop").is_dir(),
		help="Copy the local bbdop sources into the container before the forecast.",
	)
	return p


def build_forecast_command(args: argparse.Namespace) -> list[str]:
	"""Build the ssh command that runs the forecast in the container.

	Args:
		args: Parsed arguments.

	Returns:
		The command as an argument list.
	"""
	parts = [
		"pct exec",
		str(args.ct),
		"-- /opt/bbdop/.venv/bin/bbdop-instance --root",
		shlex.quote(args.data_root),
		"forecast --model",
		args.model,
		"--init",
		args.init,
		"--steps",
		str(args.steps),
		"--members",
		str(args.members),
		"--seed",
		str(args.seed),
		"--products",
		args.products,
		"--region",
		args.region,
		"--resolution",
		str(args.resolution),
		"--gpus",
		args.gpus,
		"--chunk",
		str(args.chunk),
		"--decode-interval-hours",
		str(args.decode_interval_hours),
	]
	if args.obs_root:
		parts += ["--obs-root", shlex.quote(args.obs_root)]
	if args.out:
		parts += ["--out", shlex.quote(args.out)]
	return ["ssh", args.host, " ".join(parts)]


def build_sync_command(args: argparse.Namespace, repo_root: str = str(REPO_ROOT)) -> list[str]:
	"""Build the command that copies the bbdop sources into the container.

	The command packs src/bbdop/*.py, the probes, and the terrain with tar and unpacks it inside the container.

	Args:
		args: Parsed arguments.
		repo_root: Directory that holds the src/bbdop folder.

	Returns:
		The command as an argument list.
	"""
	pack = f"set -o pipefail; cd {shlex.quote(repo_root)} && tar -cf - src/bbdop/*.py assets/probes/*.npz assets/*.zarr"
	unpack = f"pct exec {args.ct} -- tar --no-same-owner -xf - -C /opt/bbdop"
	return ["bash", "-c", f"{pack} | ssh {shlex.quote(args.host)} {shlex.quote(unpack)}"]


def restore_profile(
	gpuctl_bin: str,
	profile: str,
	runner: Runner = run_command,
	sleep: Callable[[float], None] = time.sleep,
	retries: int = 3,
	delay_seconds: float = 2.5,
) -> None:
	"""Restore a prior GPU switchboard profile, retrying if the 2-second poller lags.

	Args:
		gpuctl_bin: Name or path of the gpuctl tool.
		profile: Target profile identifier to restore.
		runner: Function that runs a command and returns its output.
		sleep: Function that pauses for a number of seconds.
		retries: Maximum attempts after exit code 3 busy lag.
		delay_seconds: Delay between attempts in seconds.

	Raises:
		RuntimeError: If restoration still fails after retries.
	"""
	for attempt in range(retries):
		try:
			runner([gpuctl_bin, "switch", profile])
			return
		except RuntimeError as exc:
			if "failed (3)" not in str(exc) or attempt + 1 >= retries:
				raise
			sleep(delay_seconds)


def run_lambda_forecast(args: argparse.Namespace, runner: Runner = run_command) -> str:
	"""Switch to the bbdop profile, run the forecast, and restore the old profile.

	Args:
		args: Parsed arguments.
		runner: Function that runs a command and returns its output.

	Returns:
		The standard output of the forecast command.

	Raises:
		RuntimeError: If a safety check or a command fails.
	"""
	prev_profile = read_previous_profile(args.gpuctl, runner)
	if prev_profile != "bbdop":
		runner([args.gpuctl, "switch", "bbdop"])
	try:
		if args.sync_code:
			runner(build_sync_command(args))
		return runner(build_forecast_command(args))
	finally:
		if prev_profile != "bbdop" and not args.keep_warm:
			restore_profile(args.gpuctl, prev_profile, runner=runner)


def main(argv: Sequence[str] | None = None) -> int:
	"""Run the bbdop-lambda command.

	Args:
		argv: Optional argument list. Uses sys.argv when None.

	Returns:
		Process exit code (0 on success).
	"""
	print(run_lambda_forecast(build_parser().parse_args(argv)))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
