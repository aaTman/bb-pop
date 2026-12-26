"""One-shot forecast runner for a GPU machine that we reach over SSH."""

from __future__ import annotations

import argparse
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path

from bbdop.gpu_gate import GpuGate, Runner, load_gate
from bbdop.site import load_site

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


def build_parser() -> argparse.ArgumentParser:
	"""Construct the argument parser for bbdop-lambda.

	Returns:
		Configured ArgumentParser.
	"""
	site = load_site()
	p = argparse.ArgumentParser(prog="bbdop-lambda", description="Run a one-shot multi-GPU forecast over SSH.")
	p.add_argument("--host", default=site.ssh_host, help="SSH name of the GPU machine.")
	p.add_argument("--enter", default=site.enter, help="Command prefix that runs a command in the model's container.")
	p.add_argument("--data-root", default=site.model_data_root, help="Data directory as the model sees it.")
	p.add_argument("--keep-warm", action="store_true", help="Do not release the GPUs at the end.")
	p.add_argument("--model", default="bb-pop", help="Model variant to run.")
	p.add_argument("--init", default="2026-08-07T00", help="Initialization time.")
	p.add_argument("--steps", type=int, default=2, help="Number of 6-hour steps.")
	p.add_argument("--members", type=int, default=4, help="Number of ensemble members.")
	p.add_argument("--seed", type=int, default=0, help="Random seed for ensemble noise.")
	p.add_argument("--products", default="surface,upper", help="Comma-separated products to decode.")
	p.add_argument("--region", choices=("global", "conus"), default="global", help="Spatial output domain.")
	p.add_argument("--resolution", type=float, default=0.25, help="Regional grid resolution in degrees.")
	p.add_argument("--gpus", default="0,1,2,3", help="GPU indices as the model sees them.")
	p.add_argument("--chunk", type=int, default=2, help="Members decoded together per GPU.")
	p.add_argument("--out", default=None, help="Output directory as the model sees it.")
	p.add_argument("--decode-interval-hours", type=int, default=6, help="Spacing of CONUS output times in hours.")
	p.add_argument("--obs-root", default=None, help="Observation stores directory as the model sees it.")
	p.add_argument(
		"--sync-code",
		action=argparse.BooleanOptionalAction,
		default=REPO_ROOT.joinpath("src", "bbdop").is_dir(),
		help="Copy the local bbdop sources to the GPU machine before the forecast.",
	)
	return p


def build_forecast_command(args: argparse.Namespace) -> list[str]:
	"""Build the ssh command that runs the forecast.

	Args:
		args: Parsed arguments.

	Returns:
		The command as an argument list.
	"""
	parts = [
		args.enter,
		"/opt/bbdop/.venv/bin/bbdop-instance --root",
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
	return ["ssh", args.host, " ".join(parts).strip()]


def build_sync_command(args: argparse.Namespace, repo_root: str = str(REPO_ROOT)) -> list[str]:
	"""Build the command that copies the bbdop sources to the GPU machine.

	The command packs src/bbdop/*.py, the probes, and the terrain with tar and unpacks it in /opt/bbdop.

	Args:
		args: Parsed arguments.
		repo_root: Directory that holds the src/bbdop folder.

	Returns:
		The command as an argument list.
	"""
	pack = f"set -o pipefail; cd {shlex.quote(repo_root)} && tar -cf - src/bbdop/*.py assets/probes/*.npz assets/*.zarr"
	unpack = f"{args.enter} tar --no-same-owner -xf - -C /opt/bbdop".strip()
	return ["bash", "-c", f"{pack} | ssh {shlex.quote(args.host)} {shlex.quote(unpack)}"]


def run_lambda_forecast(args: argparse.Namespace, runner: Runner = run_command, gate: GpuGate | None = None) -> str:
	"""Take the GPUs, run the forecast, and give the GPUs back.

	Args:
		args: Parsed arguments.
		runner: Function that runs a command and returns its output.
		gate: GPU sharing module. Defaults to the one in the local settings.

	Returns:
		The standard output of the forecast command.

	Raises:
		RuntimeError: If a safety check or a command fails.
	"""
	gate = gate or load_gate()
	previous = gate.check(runner)
	gate.acquire(previous, runner)
	try:
		if args.sync_code:
			runner(build_sync_command(args))
		return runner(build_forecast_command(args))
	finally:
		if not args.keep_warm:
			gate.release(previous, runner)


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
