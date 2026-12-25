"""Train linear probes for TCWV and PRECIP_RATE on 2025 inputs and check them on 2026.

The flow has three steps.

1. build-obs: copy Brightband's archive or grid a six-day NNJA-AI sample for a smoke test.
2. latents: run bb-dop on the GPU container for each cycle and copy the latent files back.
3. fit: pair the latents with ARCO-ERA5 targets, fit ridge probes, test them on 2026, and save them.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import xarray as xr
import zarr

from bbdop.probe import LinearProbe, load_probe, save_probe
from bbdop.site import load_site

GRID_STEP = 6
NLAT = 121
NLON = 240
LAT_LIMIT = 60.0
RIDGES = (1.0, 10.0, 100.0, 1000.0)
ERA5_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
ERA5_EPOCH = dt.datetime(1900, 1, 1, tzinfo=dt.UTC)
PRECIP_HOURS_BEFORE = 2
PRECIP_HOURS_AFTER = 3
SAMPLE_START = dt.datetime(2025, 7, 11, 0, tzinfo=dt.UTC)
SAMPLE_END = dt.datetime(2025, 7, 16, 12, tzinfo=dt.UTC)
HOLDOUTS = [dt.datetime(2026, month, 7, tzinfo=dt.UTC) for month in range(1, 10)]
HOLDOUT_INIT = dt.datetime(2026, 8, 7, 0, tzinfo=dt.UTC)
ROOT = Path(__file__).resolve().parents[2]
PREPBUFR_TABLES = ("ADPSFC", "ADPUPA", "AIRCAR", "AIRCFT", "SFCSHP")
SWATH_PRODUCTS = ("amsua", "mhs", "himawari")
WINDOW_BEFORE_HOURS = 21
WINDOW_AFTER_HOURS = 3
Runner = Callable[[Sequence[str]], str]


def cycle_times(start: dt.datetime, end: dt.datetime, step_hours: int = 12) -> list[dt.datetime]:
	"""List initialization times from start to end, both included.

	Args:
		start: First initialization time.
		end: Last initialization time.
		step_hours: Hours between cycles.

	Returns:
		The initialization times in order.
	"""
	out = []
	now = start
	while now <= end:
		out.append(now)
		now += dt.timedelta(hours=step_hours)
	return out


def training_cycle_times(*, smoke: bool = False) -> list[dt.datetime]:
	"""List daily 2025 cycles or the short July test.

	Args:
		smoke: Use the 12 July cycles from the public NNJA-AI sample.

	Returns:
		The initialization times.
	"""
	if smoke:
		return cycle_times(SAMPLE_START, SAMPLE_END, 12)
	return cycle_times(dt.datetime(2025, 1, 1, tzinfo=dt.UTC), dt.datetime(2025, 12, 31, tzinfo=dt.UTC), 24)


def era5_index(valid: dt.datetime) -> int:
	"""Find the ARCO-ERA5 time index of an hour.

	Args:
		valid: Valid time in UTC.

	Returns:
		The number of hours since 1900-01-01.
	"""
	return int((valid - ERA5_EPOCH) / dt.timedelta(hours=1))


def subsample_grid(field: np.ndarray) -> np.ndarray:
	"""Take every sixth point of a 0.25 degree field to get the 1.5 degree probe grid.

	Args:
		field: Array with trailing dims 721 x 1440.

	Returns:
		Array with trailing dims 121 x 240.
	"""
	return field[..., ::GRID_STEP, ::GRID_STEP]


def mean_precip_rate(accum: np.ndarray) -> np.ndarray:
	"""Average hourly ERA5 precipitation accumulations into a rate in mm per hour.

	Args:
		accum: Accumulations in metres with shape (hours, 721, 1440).

	Returns:
		Mean rate in mm per hour on the 121 x 240 grid. The values are not negative.
	"""
	return np.maximum(subsample_grid(accum.mean(axis=0)) * 1000.0, 0.0).astype(np.float32)


def lat_mask() -> np.ndarray:
	"""Mark the grid cells with |latitude| <= 60 degrees.

	Returns:
		A boolean array of shape (121, 240).
	"""
	lats = 90.0 - 1.5 * np.arange(NLAT)
	return np.repeat((np.abs(lats) <= LAT_LIMIT)[:, None], NLON, axis=1)


def cell_mean_rain(field: np.ndarray) -> np.ndarray:
	"""Average an ERA5 map over centred 1.5 degree cells.

	Args:
		field: Rain rates on the 0.25 degree ERA5 grid, north to south.

	Returns:
		A map with longitude wrapping and area weights. Neighbouring cells split edge pixels.
	"""
	rain = xr.DataArray(field, dims=("lat", "lon"))
	offsets = np.arange(-3, 4)
	edges = xr.DataArray([0.5, 1, 1, 1, 1, 1, 0.5], dims="offset")
	cols = xr.DataArray((np.arange(NLON)[:, None] * GRID_STEP + offsets) % field.shape[1], dims=("x", "offset"))
	zonal = (rain.isel(lon=cols) * edges).sum("offset", skipna=False) / GRID_STEP
	rows = xr.DataArray(np.arange(NLAT)[:, None] * GRID_STEP + offsets, dims=("y", "offset"))
	weights = edges * np.cos(np.deg2rad(90 - rows / 4)).clip(min=0)
	mean = (zonal.isel(lat=rows.clip(0, field.shape[0] - 1)) * weights).sum("offset", skipna=False)
	return (mean / weights.sum("offset")).transpose("y", "x").values.astype(np.float32)


def load_era5_targets(
	group: zarr.Group, valid: dt.datetime, *, area_average: bool = False
) -> tuple[np.ndarray, np.ndarray]:
	"""Read the TCWV and PRECIP_RATE targets of one valid time.

	The precipitation window runs from valid - 2 h to valid + 3 h in hourly accumulations.
	This covers the 6 h window centred on the valid time.

	Args:
		group: Open ARCO-ERA5 Zarr group.
		valid: Valid time in UTC.
		area_average: Average rain over each model cell for the annual fit.

	Returns:
		TCWV in kg m-2 and PRECIP_RATE in mm h-1, both of shape (121, 240).
	"""
	idx = era5_index(valid)
	tcwv_array = group["total_column_water_vapour"]
	precip_array = group["total_precipitation"]
	assert isinstance(tcwv_array, zarr.Array)
	assert isinstance(precip_array, zarr.Array)
	tcwv = subsample_grid(np.asarray(tcwv_array[idx]))
	accum = np.asarray(precip_array[idx - PRECIP_HOURS_BEFORE : idx + PRECIP_HOURS_AFTER + 1])
	rain = cell_mean_rain(np.maximum(accum.mean(axis=0) * 1000, 0)) if area_average else mean_precip_rate(accum)
	return tcwv.astype(np.float32), rain


def open_era5() -> zarr.Group:
	"""Open the public ARCO-ERA5 Zarr v3 store without credentials.

	Returns:
		The open Zarr group.
	"""
	return zarr.open_group(ERA5_URL, mode="r", storage_options={"token": "anon"})


def annual_targets(work: Path, times: Sequence[dt.datetime]) -> dict[dt.datetime, tuple[np.ndarray, np.ndarray]]:
	"""Cache full maps by month so an interrupted download can resume.

	Args:
		work: Directory for the annual experiment.
		times: Training and test times in UTC.

	Returns:
		Water vapor and six-hour rain rate for each requested time.
	"""
	root = work / "targets"
	root.mkdir(parents=True, exist_ok=True)
	era5 = None
	out = {}
	for month, batch in groupby(sorted(set(times)), key=lambda t: t.strftime("%Y-%m")):
		dates = list(batch)
		stamps = np.array([t.replace(tzinfo=None) for t in dates], dtype="datetime64[ns]")
		path = root / f"{month}.zarr"
		if not path.exists():
			if era5 is None:
				era5 = open_era5()
			with ThreadPoolExecutor(max_workers=6) as pool:
				fields = list(pool.map(partial(load_era5_targets, era5, area_average=True), dates))
			dims = ("time", "latitude", "longitude")
			ds = xr.Dataset(
				{
					"TCWV": (dims, np.stack([f[0] for f in fields]), {"units": "kg m-2"}),
					"PRECIP_RATE": (dims, np.stack([f[1] for f in fields]), {"units": "mm h-1"}),
				},
				coords={"time": stamps, "latitude": 90 - 1.5 * np.arange(NLAT), "longitude": 1.5 * np.arange(NLON)},
				attrs={"source": ERA5_URL, "rain_window": "six hours centred on time"},
			)
			encoding = {name: {"chunks": (1, NLAT, NLON)} for name in ds.data_vars}
			with TemporaryDirectory(dir=root) as temp:
				store = Path(temp) / path.name
				ds.to_zarr(store, encoding=encoding, zarr_format=2)
				store.rename(path)
			print(f"Saved {month} ({len(dates)} times)", file=sys.stderr, flush=True)
		with xr.open_zarr(path, chunks=None) as stored:
			data = stored.sel(time=stamps).load()
			for i, valid in enumerate(dates):
				out[valid] = data.TCWV.values[i], data.PRECIP_RATE.values[i]
	return out


def latent_features(path: Path, steps: Sequence[int]) -> np.ndarray:
	"""Read latent states of a saved forecast as feature matrices.

	Args:
		path: File that Forecast.save wrote.
		steps: Latent step indices to read. Step k is at init + 6 k hours.

	Returns:
		Float32 array of shape (len(steps), cells, channels) for the first member.
	"""
	latents = torch.load(path, map_location="cpu", weights_only=True)["latents"]
	out = []
	for k in steps:
		z = latents[0, k].float()
		out.append(z.reshape(z.shape[0], -1).T.contiguous().numpy())
	return np.stack(out)


@dataclasses.dataclass
class Group:
	"""A block of training pairs that belongs to one cross-validation fold.

	Attributes:
		x: Features of shape (n, channels).
		y: Targets of shape (n,) in physical units.
		fold: Fold label. Groups with the same label leave the fit together.
	"""

	x: np.ndarray
	y: np.ndarray
	fold: int


def solve_ridge(gram: np.ndarray, xty: np.ndarray, ridge: float) -> tuple[np.ndarray, float]:
	"""Solve ridge regression from normal equations. The last row and column belong to the bias.

	Args:
		gram: Matrix X'X of the features with a column of ones appended.
		xty: Vector X'y.
		ridge: Penalty on the weights. The bias has no penalty.

	Returns:
		The float32 weights and the bias.
	"""
	penalty = ridge * np.eye(gram.shape[0])
	penalty[-1, -1] = 0.0
	coef = np.linalg.solve(gram + penalty, xty)
	return coef[:-1].astype(np.float32), float(coef[-1])


def regression_metrics(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
	"""Compute R2, correlation, and RMSE.

	Args:
		pred: Predictions.
		truth: Observed values.

	Returns:
		A dict with the keys r2, corr, and rmse.
	"""
	p = np.asarray(pred, dtype=np.float64).ravel()
	t = np.asarray(truth, dtype=np.float64).ravel()
	sse = float(np.sum((p - t) ** 2))
	sst = float(np.sum((t - t.mean()) ** 2))
	corr = float(np.corrcoef(p, t)[0, 1]) if p.std() > 0 and t.std() > 0 else float("nan")
	return {"r2": 1.0 - sse / sst, "corr": corr, "rmse": float(np.sqrt(sse / t.size)), "n": float(t.size)}


def evaluate_probe(probe: LinearProbe, x: np.ndarray, y: np.ndarray) -> dict[str, float]:
	"""Score a probe on features and physical targets.

	Args:
		probe: The probe to score.
		x: Features of shape (n, channels).
		y: Targets in physical units.

	Returns:
		R2, correlation, and RMSE in physical units.
	"""
	return regression_metrics(probe.predict(x), y)


def normal_equations(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	"""Build X'X and X'y with a column of ones appended to X.

	Args:
		x: Features of shape (n, channels).
		y: Targets of shape (n,).

	Returns:
		The matrix X'X and the vector X'y in float64.
	"""
	x_aug = np.empty((x.shape[0], x.shape[1] + 1), dtype=np.float64)
	x_aug[:, :-1] = x
	x_aug[:, -1] = 1.0
	return x_aug.T @ x_aug, x_aug.T @ y


def fit_best_probe(
	groups: Sequence[Group],
	name: str,
	units: str,
	ridges: Sequence[float] = RIDGES,
	clip_min: float | None = None,
	transform: str = "identity",
) -> tuple[LinearProbe, dict[float, float]]:
	"""Fit a ridge probe and pick the ridge with leave-fold-out cross-validation.

	The score of a ridge is the RMSE in physical units over all left-out folds.

	Args:
		groups: Training groups. Each group has a fold label.
		name: Variable name.
		units: Unit label.
		ridges: Ridge strengths to compare.
		clip_min: Lower limit of the output, or None.
		transform: "identity" or "expm1". With "expm1" the fit uses log1p of the targets.

	Returns:
		The probe fitted on all groups and a map from each ridge to its RMSE.
	"""

	def fit_target(y: np.ndarray) -> np.ndarray:
		return np.log1p(np.maximum(y, 0.0)) if transform == "expm1" else y

	folds: dict[int, list[Group]] = {}
	for group in groups:
		folds.setdefault(group.fold, []).append(group)
	dim = groups[0].x.shape[1] + 1
	stats = {}
	for fold, held in folds.items():
		gram, xty = np.zeros((dim, dim)), np.zeros(dim)
		for group in held:
			matrix, vector = normal_equations(group.x, fit_target(group.y))
			gram += matrix
			xty += vector
		stats[fold] = gram, xty
	total_gram = np.sum([s[0] for s in stats.values()], axis=0)
	total_xty = np.sum([s[1] for s in stats.values()], axis=0)
	scores: dict[float, float] = {}
	for ridge in ridges:
		sq_err = 0.0
		count = 0
		for fold, held in folds.items():
			gram, xty = stats[fold]
			weights, bias = solve_ridge(total_gram - gram, total_xty - xty, ridge)
			probe = LinearProbe(weights, bias, name, units, clip_min, transform)
			for group in held:
				sq_err += float(np.sum((probe.predict(group.x) - group.y) ** 2))
				count += group.y.size
		scores[ridge] = float(np.sqrt(sq_err / count))
	best = min(scores, key=lambda r: scores[r])
	weights, bias = solve_ridge(total_gram, total_xty, best)
	return LinearProbe(weights, bias, name, units, clip_min, transform), scores


def build_latent_script(
	inits: Sequence[str],
	obs_root: str,
	out_dir: str,
	gpus: Sequence[int],
	model: str,
	steps: int,
	obs_dirs: Mapping[str, str] | None = None,
) -> str:
	"""Build the shell script that runs a short forecast for each cycle in the container.

	One background loop runs for each GPU. The cycles go round-robin to the loops.

	Args:
		inits: Initialization times as YYYY-MM-DDTHH.
		obs_root: Directory with one observation directory for each cycle, named YYYYMMDDTHH.
		out_dir: Directory for the latent files, named YYYYMMDDTHH.pt.
		gpus: GPU indices inside the container.
		model: Model name.
		steps: Number of 6 hour steps.
		obs_dirs: Optional override of the observation directory for some cycles.

	Returns:
		The script text.
	"""
	lines = ["export BBPOP_WEIGHTS=/data/weights", f"mkdir -p {shlex.quote(out_dir)} || exit 1", "pids=()"]
	for slot, gpu in enumerate(gpus):
		jobs = []
		for init in inits[slot :: len(gpus)]:
			tag = init.replace("-", "").replace(":", "")
			count = 16 if tag in {tag_of(t) for t in HOLDOUTS} else steps
			obs = (obs_dirs or {}).get(init, f"{obs_root}/{tag}")
			jobs.append(
				f"CUDA_VISIBLE_DEVICES={gpu} /opt/bbdop/.venv/bin/bbdop-instance --root /data shard-worker "
				f"--model {shlex.quote(model)} --init {shlex.quote(init)} --steps {count} "
				f"--member-ids 0 --device cuda:0 --obs {shlex.quote(obs)} "
				f"--out-file {shlex.quote(out_dir + '/' + tag + '.pt')}"
			)
		if jobs:
			lines.append("(" + " && ".join(jobs) + ") &")
			lines.append("pids+=($!)")
	lines.extend(["status=0", 'for pid in "${pids[@]}"; do wait "$pid" || status=1; done', 'exit "$status"'])
	return "\n".join(lines) + "\n"


def run_latents(
	inits: Sequence[str],
	args: argparse.Namespace,
	runner: Runner,
	obs_dirs: Mapping[str, str] | None = None,
) -> None:
	"""Stage observations, run the forecasts on the GPU container, and pull the latent files.

	Args:
		inits: Initialization times as YYYY-MM-DDTHH.
		args: Parsed arguments with host, ct, gpuctl, gpus, local_obs, local_latents, and model.
		runner: Function that runs a command and returns its output.
		obs_dirs: Optional override of the container observation directory for some cycles.

	Raises:
		RuntimeError: If a safety check or a command fails. The GPU profile is restored first.
	"""
	from bbdop.lambda_run import read_previous_profile, restore_profile
	from bbdop.overnight import build_pull_surface_command, build_stage_obs_command

	previous = read_previous_profile(args.gpuctl, runner)
	obs = "/obs/hist2025" if args.smoke else "/obs/annual2025"
	lat = "/latents/smoke" if args.smoke else "/latents/annual2025"
	data_root = load_site().data_root
	remote_obs = f"{data_root}{obs}"
	remote_lat = f"{data_root}{lat}"
	runner(build_stage_obs_command(Path(args.local_obs), remote_obs, args.host))
	if read_previous_profile(args.gpuctl, runner) != previous:
		raise RuntimeError("GPU profile changed while staging observations.")
	if previous != "bbdop":
		runner([args.gpuctl, "switch", "bbdop"])
	try:
		gpus = [int(g) for g in args.gpus.split(",")]
		script = build_latent_script(inits, f"/data{obs}", f"/data{lat}", gpus, args.model, args.steps, obs_dirs)
		runner(["ssh", args.host, f"pct exec {args.ct} -- bash -c {shlex.quote(script)}"])
	finally:
		if previous != "bbdop":
			restore_profile(args.gpuctl, previous, runner=runner)
	runner(build_pull_surface_command(remote_lat, Path(args.local_latents), args.host))


def tag_of(init: dt.datetime) -> str:
	"""Format an initialization time as YYYYMMDDTHH.

	Args:
		init: Initialization time.

	Returns:
		The tag text.
	"""
	return init.strftime("%Y%m%dT%H")


def load_training_records(dates: Sequence[str]) -> dict[str, dict[str, np.ndarray]]:
	"""Read and join NNJA-AI records of several days.

	Args:
		dates: Observation dates as YYYY-MM-DD.

	Returns:
		Records by name: "prepbufr" and each swath product.
	"""
	import gcsfs

	from bbdop.nnja import (
		SWATH_TABLES,
		prepbufr_columns,
		prepbufr_records,
		read_nnja_day,
		swath_records,
	)

	fs = gcsfs.GCSFileSystem(token="anon")
	parts: dict[str, list[dict[str, np.ndarray]]] = {"prepbufr": [], **{p: [] for p in SWATH_PRODUCTS}}
	for date in dates:
		for name in PREPBUFR_TABLES:
			table = read_nnja_day(fs, f"conv/prepbufr/{name}", f"prepbufr.{name}", date, prepbufr_columns(name))
			parts["prepbufr"].append(prepbufr_records(table, name))
		for product in SWATH_PRODUCTS:
			path, stem = SWATH_TABLES[product]
			parts[product].append(swath_records(read_nnja_day(fs, path, stem, date), product))
	return {key: {k: np.concatenate([p[k] for p in chunks]) for k in chunks[0]} for key, chunks in parts.items()}


def select_window(rec: Mapping[str, np.ndarray], target: dt.datetime) -> dict[str, np.ndarray]:
	"""Keep the records inside the time window of a cycle.

	Args:
		rec: Records with a time array, or head and tmb arrays.
		target: Initialization time.

	Returns:
		The records of the window.
	"""
	start = (target - dt.timedelta(hours=WINDOW_BEFORE_HOURS)).timestamp()
	end = (target + dt.timedelta(hours=WINDOW_AFTER_HOURS)).timestamp()
	if "head" in rec:
		keep = (rec["head"][:, 0] >= start) & (rec["head"][:, 0] < end)
	else:
		keep = (rec["time"] >= start) & (rec["time"] < end)
	return {k: v[keep] for k, v in rec.items()}


def build_cycle_obs(
	records: Mapping[str, Mapping[str, np.ndarray]], target: dt.datetime, out_dir: Path, template: Path
) -> dict:
	"""Grid the records of one cycle and write the observation stores.

	Args:
		records: Output of load_training_records.
		target: Initialization time.
		out_dir: Output directory for the Zarr stores.
		template: Directory of demo stores that give the store layout.

	Returns:
		The summary of write_live_obs_stores.
	"""
	from bbdop.live_nomads import grid_prepbufr_records, grid_swath_records, write_live_obs_stores

	merged: dict[str, dict[str, np.ndarray]] = dict(
		grid_prepbufr_records(select_window(records["prepbufr"], target), target)
	)
	for product in SWATH_PRODUCTS:
		merged[product] = grid_swath_records(select_window(records[product], target), target, product)
	return write_live_obs_stores(out_dir, target, merged, template_dir=template)


def build_groups(
	latent_dir: Path,
	targets: Mapping[str, tuple[np.ndarray, np.ndarray]],
	inits: Sequence[dt.datetime],
	steps: Sequence[int],
	*,
	sample_per_time: int | None = None,
) -> dict[str, list[Group]]:
	"""Pair latent features with ERA5 targets.

	Args:
		latent_dir: Directory with the latent files.
		targets: Map from "<tag>_<step>" to (TCWV, PRECIP_RATE) arrays of shape (121, 240).
		inits: Initialization times.
		steps: Latent steps to use.
		sample_per_time: Draw this many cells per field and time for monthly cross-validation.

	Returns:
		Groups for "TCWV" and "PRECIP_RATE". Group by valid date to keep repeated ERA5 targets together.
	"""
	indices = {"TCWV": np.arange(NLAT * NLON), "PRECIP_RATE": np.flatnonzero(lat_mask())}
	rng = np.random.default_rng(2025)
	groups: dict[str, list[Group]] = {"TCWV": [], "PRECIP_RATE": []}
	for init in inits:
		feats = latent_features(latent_dir / f"{tag_of(init)}.pt", steps)
		for pos, k in enumerate(steps):
			valid = init + dt.timedelta(hours=6 * k)
			fold = valid.month if sample_per_time else valid.date().toordinal()
			for name, field in zip(indices, targets[f"{tag_of(init)}_{k}"], strict=True):
				cells = indices[name]
				if sample_per_time:
					cells = rng.choice(cells, sample_per_time, replace=False)
				groups[name].append(Group(feats[pos][cells], field.ravel()[cells].astype(np.float64), fold))
	return groups


def fit_all(
	groups: Mapping[str, list[Group]],
) -> tuple[dict[str, LinearProbe], dict[str, LinearProbe], dict[str, object]]:
	"""Fit TCWV and both PRECIP_RATE variants and pick the best of each variable by cross-validation.

	Args:
		groups: Output of build_groups.

	Returns:
		The winning probes, all candidates, and cross-validation scores.
	"""
	report: dict[str, object] = {}
	candidates: dict[str, tuple[LinearProbe, dict[float, float]]] = {
		"TCWV": fit_best_probe(groups["TCWV"], "TCWV", "kg m-2", clip_min=0.0),
		"PRECIP_RATE_identity": fit_best_probe(groups["PRECIP_RATE"], "PRECIP_RATE", "mm h-1", clip_min=0.0),
		"PRECIP_RATE_expm1": fit_best_probe(
			groups["PRECIP_RATE"], "PRECIP_RATE", "mm h-1", clip_min=0.0, transform="expm1"
		),
	}
	for key, (_, scores) in candidates.items():
		report[f"cv_rmse_{key}"] = {str(r): s for r, s in scores.items()}
	precip = min(("PRECIP_RATE_identity", "PRECIP_RATE_expm1"), key=lambda k: min(candidates[k][1].values()))
	report["precip_variant"] = precip
	winners = {"TCWV": candidates["TCWV"][0], "PRECIP_RATE": candidates[precip][0]}
	return winners, {k: v[0] for k, v in candidates.items()}, report


def score_groups(
	candidates: Mapping[str, LinearProbe], groups: Mapping[str, list[Group]]
) -> dict[str, dict[str, float]]:
	"""Score each candidate without copying the feature matrices.

	Args:
		candidates: Probes to evaluate.
		groups: Samples by target field.

	Returns:
		Errors and correlations in physical units.
	"""
	scores = {}
	for key, probe in candidates.items():
		samples = groups[probe.name]
		pred = np.concatenate([probe.predict(g.x) for g in samples])
		truth = np.concatenate([g.y for g in samples])
		scores[key] = regression_metrics(pred, truth)
		if probe.name == "PRECIP_RATE":
			scores[key].update(
				{
					"forecast_fraction_ge_0.1": float(np.mean(pred >= 0.1)),
					"observed_fraction_ge_0.1": float(np.mean(truth >= 0.1)),
					"forecast_ge_1": int(np.sum(pred >= 1)),
					"observed_ge_1": int(np.sum(truth >= 1)),
					"hits_ge_1": int(np.sum((truth >= 1) & (pred >= 1))),
				}
			)
	return scores


def build_parser() -> argparse.ArgumentParser:
	"""Build the argument parser of bbdop-train-probes.

	Returns:
		The parser.
	"""
	site = load_site()
	p = argparse.ArgumentParser(prog="bbdop-train-probes", description="Train TCWV and PRECIP_RATE probes.")
	p.add_argument("--smoke", action="store_true", help="Use only the July sample and August demo.")
	p.add_argument("--work", type=Path, help="Working directory for observations and model states.")
	p.add_argument("--template", type=Path, default=ROOT / "instance" / "obs" / "demo", help="Demo stores.")
	p.add_argument(
		"--assets", type=Path, help="Probe output directory. Defaults to candidates under the work directory."
	)
	sub = p.add_subparsers(dest="command", required=True)
	sub.add_parser("build-obs", help="Copy the Brightband archive or grid the short July sample.")
	sub.add_parser("build-targets", help="Cache the annual ERA5 training and test targets.")
	lat = sub.add_parser("latents", help="Run bb-dop on the GPU container for all cycles.")
	lat.add_argument("--host", default=site.ssh_host)
	lat.add_argument("--ct", type=int, default=site.container)
	lat.add_argument("--gpuctl", default="gpuctl")
	lat.add_argument("--gpus", default="0,1,2")
	lat.add_argument("--model", choices=["bb-dop"], default="bb-dop")
	sub.add_parser("fit", help="Fit the probes, test on 2026, and save them.")
	return p


def main(argv: Sequence[str] | None = None) -> int:
	"""Run bbdop-train-probes.

	Args:
		argv: Optional argument list.

	Returns:
		Exit code 0 on success.
	"""
	from bbdop.lambda_run import run_command

	args = build_parser().parse_args(argv)
	inits = training_cycle_times(smoke=args.smoke)
	holdouts = [HOLDOUT_INIT] if args.smoke else HOLDOUTS
	args.work = args.work or ROOT / "instance" / ("probe_training" if args.smoke else "probe_annual")
	obs_root = args.work / "obs"
	latent_dir = args.work / "latents"
	if args.command == "build-obs" and not args.smoke:
		print(
			run_command(
				[
					sys.executable,
					"-m",
					"bbpop.copy",
					"--model",
					"bb-dop",
					"--weights",
					str(ROOT / "instance" / "weights"),
					"--start",
					inits[0].strftime("%Y-%m-%dT%H"),
					"--end",
					holdouts[-1].strftime("%Y-%m-%dT%H"),
					"--out",
					str(obs_root),
				]
			)
		)
	elif args.command == "build-obs":
		dates = sorted({(i + dt.timedelta(days=d)).strftime("%Y-%m-%d") for i in inits for d in (-1, 0)})
		records = load_training_records(dates)
		for init in inits:
			summary = build_cycle_obs(records, init, obs_root / tag_of(init), args.template)
			print(tag_of(init), json.dumps(summary))
	elif args.command == "build-targets":
		if args.smoke:
			raise ValueError("The July sample reads its reference data during fit.")
		annual_targets(args.work, list(target_times(inits, holdouts, range(4)).values()))
	elif args.command == "latents":
		args.local_obs = str(obs_root)
		args.local_latents = str(latent_dir)
		args.steps = 4 if args.smoke else 3
		names = [i.strftime("%Y-%m-%dT%H") for i in [*inits, *holdouts]]
		paths = {names[-1]: "/data/obs/demo"} if args.smoke else dict.fromkeys(names, "/data/obs/annual2025")
		run_latents(names, args, run_command, paths)
	else:
		report = run_fit(args.work, args.assets or args.work / "candidates", smoke=args.smoke)
		print(json.dumps(report, indent=2))
	return 0


def target_times(inits: Sequence[dt.datetime], holdouts: Sequence[dt.datetime], steps: range) -> dict[str, dt.datetime]:
	"""Map each model state to its reference time.

	Args:
		inits: Training cycles.
		holdouts: Independent 96-hour test cycles.
		steps: Six-hour steps for training.

	Returns:
		The valid time of each cycle and step.
	"""
	return {
		f"{tag_of(init)}_{k}": init + dt.timedelta(hours=6 * k)
		for init in [*inits, *holdouts]
		for k in (range(17) if init in holdouts else steps)
	}


def run_fit(work: Path, assets: Path, *, smoke: bool = False) -> dict[str, object]:
	"""Fit the probes on 2025, score them on 2026, and save the winners.

	Args:
		work: Working directory that holds the latent files.
		assets: Directory for the probe npz files.
		smoke: Repeat the short July test instead of the full year.

	Returns:
		The training and validation report.
	"""
	latent_dir = work / "latents"
	inits = training_cycle_times(smoke=smoke)
	holdouts = [HOLDOUT_INIT] if smoke else HOLDOUTS
	for init in [*inits, *holdouts]:
		path = latent_dir / f"{tag_of(init)}.pt"
		if not path.is_file():
			raise FileNotFoundError(path)
	steps = range(5 if smoke else 4)
	validation = range(17)
	valid_times = target_times(inits, holdouts, steps)
	if smoke:
		era5 = open_era5()
		with ThreadPoolExecutor(max_workers=4) as pool:
			futures = {t: pool.submit(load_era5_targets, era5, t) for t in set(valid_times.values())}
			targets = {key: futures[t].result() for key, t in valid_times.items()}
	else:
		cached = annual_targets(work, list(valid_times.values()))
		targets = {key: cached[t] for key, t in valid_times.items()}
	groups = build_groups(latent_dir, targets, inits, steps, sample_per_time=None if smoke else 2048)
	probes, candidates, report = fit_all(groups)
	report["training_times"] = len({t for t in valid_times.values() if t.year == 2025})
	report["holdout_cycles"] = [tag_of(t) for t in holdouts]
	report["train_pairs"] = {k: int(sum(g.y.size for g in v)) for k, v in groups.items()}
	report["train_2025"] = score_groups(candidates, groups)
	del groups
	hold = build_groups(latent_dir, targets, holdouts, validation)

	def for_steps(first: int, end: int) -> dict[str, list[Group]]:
		return {k: [g for i, g in enumerate(v) if first <= i % len(validation) < end] for k, v in hold.items()}

	report["holdout_2026"] = score_groups(candidates, for_steps(0, 3))
	comparison = probes.copy()
	if not smoke:
		for name in probes:
			comparison[f"live_{name}"] = load_probe(ROOT / "assets" / "probes" / f"{name.lower()}.npz")
	for day in range(1, 5):
		start = 1 + (day - 1) * 4
		report[f"holdout_day_{day}"] = score_groups(comparison, for_steps(start, start + 4))
	assets.mkdir(parents=True, exist_ok=True)
	save_probe(probes["TCWV"], assets / "tcwv.npz")
	save_probe(probes["PRECIP_RATE"], assets / "precip_rate.npz")
	(assets / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
	return report


if __name__ == "__main__":
	raise SystemExit(main())
