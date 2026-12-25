"""Overnight hourly forecast scheduler for live NOMADS observations and CONUS 96-hour runs."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
from collections.abc import Callable, Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from bbdop.lambda_run import (
	REPO_ROOT,
	Runner,
	read_previous_profile,
	run_command,
	run_lambda_forecast,
)
from bbdop.lambda_run import build_parser as build_lambda_parser
from bbdop.live_nomads import DEFAULT_CACHE_DIR, DEMO_OBS_DIR, build_live_obs, target_utc_hour
from bbdop.site import load_site

ObsBuilder = Callable[[dt.datetime, Path], dict[str, dict[str, dict[str, int]]]]
ProfileReader = Callable[[str, Runner], str]
LambdaRunner = Callable[[argparse.Namespace, Runner], str]


def parse_init_hour(init: str | None) -> dt.datetime:
	"""Parse an initialization hour or compute the default live UTC hour.

	Args:
		init: Optional timestamp string in YYYY-MM-DDTHH format.

	Returns:
		Whole-hour UTC datetime.
	"""
	if init:
		return dt.datetime.strptime(init, "%Y-%m-%dT%H").replace(tzinfo=dt.UTC)
	return target_utc_hour()


def update_latest_symlink(forecasts_dir: Path, target_name: str) -> Path:
	"""Atomically point forecasts_dir/latest to target_name.

	Args:
		forecasts_dir: Local forecasts root directory.
		target_name: Directory name inside forecasts_dir.

	Returns:
		Path to the updated latest symlink.
	"""
	forecasts_dir.mkdir(parents=True, exist_ok=True)
	link_path = forecasts_dir / "latest"
	tmp_link = forecasts_dir / ".latest.tmp"
	tmp_link.unlink(missing_ok=True)
	tmp_link.symlink_to(target_name)
	tmp_link.replace(link_path)
	return link_path


def build_stage_obs_command(local_obs_dir: Path, remote_obs_dir: str, host: str) -> list[str]:
	"""Build command to stream local observation Zarr stores to the GPU host.

	Args:
		local_obs_dir: Local observation directory.
		remote_obs_dir: Target directory on the Proxmox host.
		host: SSH host name.

	Returns:
		Command argument list.
	"""
	pack = f"tar -cf - -C {shlex.quote(str(local_obs_dir))} ."
	unpack = (
		f"mkdir -p {shlex.quote(remote_obs_dir)} && "
		f"tar -xf - -C {shlex.quote(remote_obs_dir)} && "
		f"chown -R 100000:100000 {shlex.quote(remote_obs_dir)}"
	)
	return ["bash", "-c", f"set -o pipefail; {pack} | ssh {shlex.quote(host)} {shlex.quote(unpack)}"]


def build_pull_surface_command(remote_zarr_dir: str, local_zarr_dir: Path, host: str) -> list[str]:
	"""Build command to stream a CONUS Zarr store back from the GPU host.

	Args:
		remote_zarr_dir: Remote Zarr directory on the Proxmox host.
		local_zarr_dir: Local Zarr destination directory.
		host: SSH host name.

	Returns:
		Command argument list.
	"""
	local_zarr_dir.mkdir(parents=True, exist_ok=True)
	remote_cmd = f"tar -cf - -C {shlex.quote(remote_zarr_dir)} ."
	local_cmd = f"tar -xf - -C {shlex.quote(str(local_zarr_dir))}"
	return ["bash", "-c", f"set -o pipefail; ssh {shlex.quote(host)} {shlex.quote(remote_cmd)} | {local_cmd}"]


def default_obs_builder(target: dt.datetime, obs_dir: Path) -> dict[str, dict[str, dict[str, int]]]:
	"""Stage live NOMADS observation Zarr stores using default local paths.

	Args:
		target: Target UTC initialization hour.
		obs_dir: Destination directory for 15 Zarr v3 stores.

	Returns:
		Summary dictionary from build_live_obs.
	"""
	return build_live_obs(target=target, out_dir=obs_dir, cache_dir=DEFAULT_CACHE_DIR, template_dir=DEMO_OBS_DIR)


def run_overnight(
	args: argparse.Namespace,
	obs_builder: ObsBuilder = default_obs_builder,
	profile_reader: ProfileReader = read_previous_profile,
	runner: Runner = run_command,
	lambda_runner: LambdaRunner = run_lambda_forecast,
) -> dict[str, object]:
	"""Stage live observations, check GPU availability, and run a 96-hour hourly forecast.

	Args:
		args: Parsed CLI arguments.
		obs_builder: Callable that creates live Zarr v3 observation stores.
		profile_reader: Callable that validates GPU idle status.
		runner: Subprocess command runner.
		lambda_runner: Callable that executes bbdop-lambda.

	Returns:
		Status dictionary suitable for JSON output.
	"""
	target = parse_init_hour(args.init)
	tag = target.strftime("%Y%m%dT%H")
	init_iso = target.strftime("%Y-%m-%dT%H")

	root = Path(args.root)
	forecasts_dir = root / "forecasts"
	forecast_name = f"live_{tag}_conus_96h"
	local_forecast_dir = forecasts_dir / forecast_name
	local_fields_zarr = local_forecast_dir / "fields_conus_0.25deg.zarr"
	local_surface_zarr = local_forecast_dir / "surface_conus_0.25deg.zarr"

	if local_fields_zarr.is_dir():
		update_latest_symlink(forecasts_dir, forecast_name)
		return {"status": "already_completed", "init": init_iso, "out": str(local_forecast_dir)}

	local_obs_dir = root / "obs" / f"live_{tag}"
	if args.refresh_obs or not (local_obs_dir / "surface.zarr").is_dir():
		obs_builder(target, local_obs_dir)

	try:
		profile_reader(args.gpuctl, runner)
	except RuntimeError as exc:
		return {"status": "waiting_for_gpus", "init": init_iso, "reason": str(exc)}

	data_root = load_site().data_root
	remote_obs = f"{data_root}/obs/live_{tag}"
	remote_forecast = f"{data_root}/forecasts/{forecast_name}"
	runner(build_stage_obs_command(local_obs_dir, remote_obs, args.host))

	lambda_args = build_lambda_parser().parse_args(
		[
			"--ct",
			str(args.ct),
			"--host",
			args.host,
			"--gpuctl",
			args.gpuctl,
			"--model",
			args.model,
			"--members",
			str(args.members),
			"--init",
			init_iso,
			"--steps",
			"16",
			"--decode-interval-hours",
			"1",
			"--region",
			"conus",
			"--resolution",
			"0.25",
			"--products",
			"surface,upper,marine,goes",
			"--gpus",
			args.gpus,
			"--chunk",
			str(args.chunk),
			"--obs-root",
			f"/data/obs/live_{tag}",
			"--out",
			f"/data/forecasts/{forecast_name}",
		]
	)
	lambda_runner(lambda_args, runner)

	local_forecast_dir.mkdir(parents=True, exist_ok=True)
	with TemporaryDirectory(dir=local_forecast_dir) as tmp:
		for store in (local_fields_zarr, local_surface_zarr):
			runner(build_pull_surface_command(f"{remote_forecast}/{store.name}", Path(tmp) / store.name, args.host))
		if local_surface_zarr.exists():
			local_surface_zarr.rename(Path(tmp) / "old_surface")
		(Path(tmp) / local_surface_zarr.name).rename(local_surface_zarr)
		(Path(tmp) / local_fields_zarr.name).rename(local_fields_zarr)
	update_latest_symlink(forecasts_dir, forecast_name)
	return {"status": "completed", "init": init_iso, "out": str(local_forecast_dir)}


def build_parser() -> argparse.ArgumentParser:
	"""Construct the argument parser for bbdop-overnight.

	Returns:
		Configured ArgumentParser.
	"""
	site = load_site()
	parser = argparse.ArgumentParser(prog="bbdop-overnight", description="Run overnight hourly 96h live forecast.")
	parser.add_argument("--root", default=str(REPO_ROOT / "instance"), help="Local instance root directory.")
	parser.add_argument("--init", default=None, help="Target UTC hour YYYY-MM-DDTHH (default: now - 45 min).")
	parser.add_argument("--model", default="bb-dop", help="Model variant to run.")
	parser.add_argument("--members", type=int, default=1, help="Number of ensemble members.")
	parser.add_argument("--ct", type=int, default=site.container, help="Container ID on Proxmox host.")
	parser.add_argument("--host", default=site.ssh_host, help="SSH host name.")
	parser.add_argument("--gpuctl", default="gpuctl", help="Path to gpuctl binary.")
	parser.add_argument("--gpus", default="0,1,2,3", help="GPU indices inside the container.")
	parser.add_argument("--chunk", type=int, default=2, help="Members decoded together per GPU.")
	parser.add_argument("--refresh-obs", action="store_true", help="Rebuild live observations even if staged.")
	return parser


def main(argv: Sequence[str] | None = None) -> int:
	"""Run the bbdop-overnight CLI.

	Args:
		argv: Optional argument list.

	Returns:
		Exit code 0 on success.
	"""
	args = build_parser().parse_args(argv)
	result = run_overnight(args)
	print(json.dumps(result))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
