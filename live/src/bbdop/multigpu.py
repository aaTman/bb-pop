"""Multi-GPU ensemble sharding for BB-POP forecasts."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from bbpop import checkpoint, forecast
from bbpop.checkpoint import Model
from bbpop.data import ObservationSource

from bbdop.flex import configure_flex
from bbdop.probe import decode_probe_grid, load_probe
from bbdop.regional import (
	CONUS_BBOX,
	build_decode_times,
	build_fields_dataset,
	build_regular_grid,
	decode_regional_grid,
	terrain_height,
)

PROBES_DIR = Path(__file__).resolve().parents[2] / "assets" / "probes"
FIELD_PRODUCTS = (("surface", None), ("marine", "BUOY"), ("goes", None), ("upper", None))


def parse_gpu_ids(spec: str) -> list[int]:
	"""Parse a GPU specification such as "0,1,2,3" or "cpu".

	Args:
		spec: Comma-separated GPU indices, "cpu", or an empty string.

	Returns:
		The GPU indices. The list is empty for "cpu" or an empty string.

	Raises:
		ValueError: If an item is not a non-negative integer.
	"""
	text = spec.strip()
	if text.lower() in ("", "cpu"):
		return []
	ids: list[int] = []
	for item in text.split(","):
		item = item.strip()
		if not item.isdigit():
			raise ValueError(f"Invalid GPU index: {item!r}")
		ids.append(int(item))
	return ids


def partition_members(total_members: int, gpu_ids: Sequence[int]) -> list[tuple[int, list[int]]]:
	"""Split member indices into contiguous shards, one per GPU.

	Args:
		total_members: Number of ensemble members.
		gpu_ids: GPU indices that can run shards.

	Returns:
		Pairs of GPU index and member indices. Early shards take any extra members. No shard is empty.
	"""
	count = min(total_members, len(gpu_ids))
	shards: list[tuple[int, list[int]]] = []
	start = 0
	for i in range(count):
		size = total_members // count + (1 if i < total_members % count else 0)
		shards.append((gpu_ids[i], list(range(start, start + size))))
		start += size
	return shards


def build_shard_noise(
	model: Model, init_time: str, n_steps: int, member_ids: Sequence[int], seed: int
) -> dict[str, np.ndarray] | None:
	"""Draw the global noise stream for each member of a shard.

	Args:
		model: Loaded model.
		init_time: Initialization time text.
		n_steps: Number of forecast steps.
		member_ids: Global member indices in this shard.
		seed: Base random seed.

	Returns:
		Noise arrays "e" and "p" for the shard, or None if the model is deterministic.
	"""
	if not model.probabilistic:
		return None
	cfg = model.net.cfg
	n_p = n_steps + int(cfg.needs_extra_step)
	draws = [forecast.member_noise(seed, init_time, m, cfg.e_noise_dim, cfg.p_noise_dim, n_p) for m in member_ids]
	return {
		"e": np.stack([e.numpy() for e, _ in draws]),
		"p": np.stack([p.numpy() for _, p in draws]),
	}


def run_shard(
	model_name: str,
	obs_path: str,
	init_time: str,
	n_steps: int,
	member_ids: Sequence[int],
	seed: int,
	chunk: int,
	device: str,
) -> forecast.Forecast:
	"""Run the forecast for one shard on one device.

	The checkpoint loads onto the device first. This makes the process visible to nvidia-smi at once.

	Args:
		model_name: Model name or checkpoint path.
		obs_path: Path to the observation stores.
		init_time: Initialization time text.
		n_steps: Number of forecast steps.
		member_ids: Global member indices in this shard.
		seed: Base random seed.
		chunk: Members decoded together on the device.
		device: Torch device name, such as "cuda:0" or "cpu".

	Returns:
		The forecast for the shard members.
	"""
	configure_flex(device)
	model = checkpoint.load(model_name, device)
	inputs = forecast.build_inputs(model, ObservationSource(obs_path), init_time, n_steps)
	noise = build_shard_noise(model, init_time, n_steps, member_ids, seed)
	return forecast.run_from_inputs(
		model, inputs, init_time, n_steps, members=len(member_ids), seed=seed, chunk=chunk, noise=noise
	)


def coordinator_device(shards: Sequence[tuple[int, Sequence[int]]]) -> str:
	"""Select the device for reassembled forecast decoding.

	Uses the first assigned GPU so post-rollout decoding runs on CUDA rather than CPU.

	Args:
		shards: Pairs of GPU index (-1 for CPU) and member indices.

	Returns:
		Torch device string such as "cuda:0" or "cpu".
	"""
	if not shards or shards[0][0] < 0:
		return "cpu"
	return f"cuda:{shards[0][0]}"


def reassemble_latents(parts: Sequence[tuple[int, torch.Tensor]]) -> torch.Tensor:
	"""Join shard latents in member order.

	Args:
		parts: Pairs of first member index and latent tensor of the shard.

	Returns:
		One latent tensor with members in order.
	"""
	return torch.cat([latents for _, latents in sorted(parts, key=lambda p: p[0])], 0)


def build_worker_command(
	model_name: str,
	init_time: str,
	n_steps: int,
	member_ids: Sequence[int],
	seed: int,
	chunk: int,
	device: str,
	obs_path: str,
	out_file: str,
) -> list[str]:
	"""Build the command line of one shard worker.

	Args:
		model_name: Model name or checkpoint path.
		init_time: Initialization time text.
		n_steps: Number of forecast steps.
		member_ids: Global member indices in this shard.
		seed: Base random seed.
		chunk: Members decoded together on the device.
		device: Torch device name inside the worker.
		obs_path: Path to the observation stores.
		out_file: Path of the shard forecast file.

	Returns:
		The command as an argument list.
	"""
	return [
		sys.executable,
		"-m",
		"bbdop.cli",
		"shard-worker",
		"--model",
		model_name,
		"--init",
		init_time,
		"--steps",
		str(n_steps),
		"--member-ids",
		",".join(str(m) for m in member_ids),
		"--seed",
		str(seed),
		"--chunk",
		str(chunk),
		"--device",
		device,
		"--obs",
		obs_path,
		"--out-file",
		out_file,
	]


def launch_workers(
	jobs: Sequence[tuple[Sequence[str], Mapping[str, str]]],
	stagger_seconds: float,
	sleep: Callable[[float], None] = time.sleep,
) -> None:
	"""Start all workers with a delay between starts, then wait for them.

	Args:
		jobs: Pairs of command and extra environment variables.
		stagger_seconds: Delay between worker starts. This avoids a joint GPU power spike.
		sleep: Function that waits for a number of seconds.

	Raises:
		RuntimeError: If any worker exits with a non-zero code. The message holds its stderr.
	"""
	procs: list[subprocess.Popen[str]] = []
	for i, (cmd, extra_env) in enumerate(jobs):
		if i > 0:
			sleep(stagger_seconds)
		env = {**os.environ, **extra_env}
		procs.append(subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
	errors: list[str] = []
	for i, proc in enumerate(procs):
		_, err = proc.communicate()
		if proc.returncode != 0:
			errors.append(f"shard {i} exited with code {proc.returncode}: {err}")
	if errors:
		raise RuntimeError("\n".join(errors))


def write_conus_fields(
	fc: forecast.Forecast,
	out_dir: Path,
	resolution_deg: float,
	decode_times: np.ndarray,
	probes_dir: Path = PROBES_DIR,
	decoded: dict[str, xr.Dataset] | None = None,
) -> Path:
	"""Write the 17-variable CONUS fields store.

	Args:
		fc: Forecast with latent states on the CPU.
		out_dir: Output directory.
		resolution_deg: Grid spacing in degrees.
		decode_times: Valid times to decode.
		probes_dir: Directory with tcwv.npz and precip_rate.npz.
		decoded: Datasets that are already decoded, by product. The function decodes the others.

	Returns:
		The path of fields_conus_<resolution>deg.zarr.
	"""
	cache = dict(decoded or {})
	terrain = terrain_height(*build_regular_grid(CONUS_BBOX, resolution_deg))
	for prod, group in FIELD_PRODUCTS:
		if prod not in cache or group is not None:
			cache[prod] = decode_regional_grid(
				fc,
				prod,
				bbox=CONUS_BBOX,
				resolution_deg=resolution_deg,
				times=decode_times,
				group=group,
				elevation_km=terrain if prod == "surface" else None,
			)
	probe_kwargs = {"bbox": CONUS_BBOX, "resolution_deg": resolution_deg, "times": decode_times}
	tcwv = decode_probe_grid(fc, load_probe(probes_dir / "tcwv.npz"), **probe_kwargs)
	precip = decode_probe_grid(fc, load_probe(probes_dir / "precip_rate.npz"), **probe_kwargs)
	ds = build_fields_dataset(cache, tcwv, precip, fc.init_time, fc.model.name, CONUS_BBOX, resolution_deg, terrain)
	path = out_dir / f"fields_conus_{resolution_deg:.2f}deg.zarr"
	chunks = (1, 1, ds.sizes["latitude"], ds.sizes["longitude"])
	ds.to_zarr(str(path), mode="w", encoding={name: {"chunks": chunks} for name in ds.data_vars})
	return path


def run_sharded_forecast(
	model_name: str,
	obs_path: str,
	init_time: str,
	n_steps: int,
	members: int,
	seed: int,
	chunk: int,
	gpus: str,
	stagger_seconds: float,
	out_dir: Path,
	products: Sequence[str],
	region: str,
	resolution: float,
	decode_interval_hours: int = 6,
	write_fields: bool = False,
) -> dict[str, str]:
	"""Run a forecast, split over GPUs, and write the outputs.

	One shard runs in this process. Several shards run in one worker process per GPU.

	Args:
		model_name: Model name or checkpoint path.
		obs_path: Path to the observation stores.
		init_time: Initialization time text.
		n_steps: Number of forecast steps.
		members: Total number of ensemble members.
		seed: Base random seed.
		chunk: Members decoded together on one device.
		gpus: GPU specification, such as "0,1,2,3" or "cpu".
		stagger_seconds: Delay between worker starts.
		out_dir: Output directory.
		products: Products to decode.
		region: "global" or "conus".
		resolution: Regional grid resolution in degrees.
		decode_interval_hours: Spacing of the regional output times in hours.
		write_fields: Write the CONUS fields store for BB-DOP. The surface product also enables this.

	Returns:
		A summary with the model name, output path, and region.

	Raises:
		RuntimeError: If a shard worker fails.
		ValueError: If the forecast uses a different model than the probes.
	"""
	if write_fields and model_name != "bb-dop":
		raise ValueError("The regional probes require BB-DOP.")
	gpu_ids = parse_gpu_ids(gpus)
	shards = partition_members(members, gpu_ids) or [(-1, list(range(members)))]
	out_dir.mkdir(parents=True, exist_ok=True)
	if len(shards) == 1:
		gpu_id = shards[0][0]
		device = "cpu" if gpu_id < 0 else f"cuda:{gpu_id}"
		fc = run_shard(model_name, obs_path, init_time, n_steps, shards[0][1], seed, chunk, device)
	else:
		files = [out_dir / f"shard_{i}.pt" for i in range(len(shards))]
		jobs = [
			(
				build_worker_command(
					model_name, init_time, n_steps, ids, seed, chunk, "cuda:0", obs_path, str(files[i])
				),
				{"CUDA_VISIBLE_DEVICES": str(gpu_id)},
			)
			for i, (gpu_id, ids) in enumerate(shards)
		]
		try:
			launch_workers(jobs, stagger_seconds)
			decode_device = coordinator_device(shards)
			configure_flex(decode_device)
			model = checkpoint.load(model_name, decode_device)
			loaded = [forecast.Forecast.load(str(f), model) for f in files]
		finally:
			for f in files:
				f.unlink(missing_ok=True)
		parts = [(ids[0], part.latents) for (_, ids), part in zip(shards, loaded, strict=True)]
		fc = forecast.Forecast(
			model,
			loaded[0].init_time,
			n_steps,
			reassemble_latents(parts),
			loaded[0].future_meta,
			loaded[0].precision,
			seed,
			chunk,
		)
	fc.save(str(out_dir / "latents.pt"))
	if region == "conus":
		times = build_decode_times(fc.init_time, n_steps, decode_interval_hours)
		terrain = terrain_height(*build_regular_grid(CONUS_BBOX, resolution))
		decoded: dict[str, xr.Dataset] = {}
		for prod in products:
			ds = decode_regional_grid(
				fc,
				prod,
				bbox=CONUS_BBOX,
				resolution_deg=resolution,
				times=times,
				elevation_km=terrain if prod == "surface" else None,
			)
			ds.to_zarr(str(out_dir / f"{prod}_conus_{resolution:.2f}deg.zarr"), mode="w")
			decoded[prod] = ds
		if write_fields or (model_name == "bb-dop" and "surface" in products):
			write_conus_fields(fc, out_dir, resolution, times, PROBES_DIR, decoded)
	else:
		fc.to_zarr(str(out_dir), products=list(products))
	return {"model": fc.model.name, "out": str(out_dir), "region": region}


def run_worker(
	model_name: str,
	obs_path: str,
	init_time: str,
	n_steps: int,
	member_ids: Sequence[int],
	seed: int,
	chunk: int,
	device: str,
	out_file: str,
) -> None:
	"""Run one shard and save its forecast file.

	Args:
		model_name: Model name or checkpoint path.
		obs_path: Path to the observation stores.
		init_time: Initialization time text.
		n_steps: Number of forecast steps.
		member_ids: Global member indices in this shard.
		seed: Base random seed.
		chunk: Members decoded together on the device.
		device: Torch device name.
		out_file: Path of the shard forecast file.
	"""
	fc = run_shard(model_name, obs_path, init_time, n_steps, member_ids, seed, chunk, device)
	fc.save(out_file)
	print(json.dumps({"shard": list(member_ids), "out": out_file}))
