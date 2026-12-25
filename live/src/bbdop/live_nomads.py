"""Download live NCEP NOMADS BUFR files and grid them into 15 Zarr v3 observation stores."""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime as dt
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import zarr

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_OBS_DIR = REPO_ROOT / "instance" / "obs" / "demo"
DEFAULT_CACHE_DIR = REPO_ROOT / "instance" / "nomads_cache"
NOMADS_BASE = "https://nomads.ncep.noaa.gov/pub/data/nccf/com/obsproc/prod"
PIXI_BIN = str(Path.home() / ".pixi" / "bin" / "pixi")
BUFR_EXTRACT_SCRIPT = Path(__file__).with_name("bufr_extract.py")

NLAT = 121
NLON = 240
NFRAMES = 4
GRID_DEG = 1.5
FRAME_SECONDS = 6 * 3600.0
HALF_FRAME_SECONDS = 3 * 3600.0

UPPER_LEVELS_PA = (
	500,
	700,
	1000,
	2000,
	3000,
	5000,
	7000,
	10000,
	15000,
	20000,
	25000,
	30000,
	40000,
	50000,
	70000,
	85000,
	92500,
	100000,
)
UPPER_DEWPOINT_PA = frozenset((30000, 40000, 50000, 70000, 85000, 92500, 100000))
AIRCRAFT_LEVELS_HPA = np.array([150, 200, 250, 300, 400, 500, 700, 850, 925, 1000], dtype=np.float64)
AIRCRAFT_LOG_P = np.log(AIRCRAFT_LEVELS_HPA)

AMSU_SAID_FLAGS = {
	3: "is_metop_b",
	4: "is_metop_a",
	5: "is_metop_c",
	206: "is_noaa_15",
	207: "is_noaa_16",
	208: "is_noaa_17",
	209: "is_noaa_18",
	223: "is_noaa_19",
}
AHI_SAID_FLAGS = {173: "is_himawari_8", 174: "is_himawari_9"}
ATMS_SAID_FLAGS = {224: "is_suomi_npp", 225: "is_noaa_20", 226: "is_noaa_21"}
MISSING_ELEVATION_M = 9999
SEAWATER_FREEZING_K = 271.0
MAX_SEA_LEVEL_ELEVATION_M = 20.0
MOORED_BUOY_T29 = (561, 563)
DRIFTING_BUOY_T29 = (562, 564)
BUFR_MARINE_T29 = (524, 530, 563, 564)
WIND_REPORT_TYPE = 200
EXTRACT_CACHE = "npz_v2"  # Change this name when the output of bufr_extract.py changes.
AMV_BANDS = {1: "IR", 2: "VIS", 3: "WVCLD", 5: "WVCLR"}
POLAR_AMV_SAIDS = (3, 4, 5, 206, 207, 208, 209, 223, 224, 225, 226, 783, 784)

Fetcher = Callable[[str, Path], None]
Extractor = Callable[[str, Path, Path], None]


@dataclasses.dataclass(frozen=True)
class NomadsFile:
	"""A single candidate BUFR file on NCEP NOMADS."""

	url: str
	rel_path: str
	kind: str
	product: str


def target_utc_hour(now: dt.datetime | None = None) -> dt.datetime:
	"""Compute the newest initialization hour that has its observations.

	Most hours need 45 minutes. The 00 and 12 UTC hours need 75 minutes, because NOAA posts the balloon reports
	about 65 minutes after the hour.

	Args:
		now: Reference UTC timestamp. Defaults to current UTC time.

	Returns:
		Whole-hour UTC datetime.
	"""
	ref = now or dt.datetime.now(dt.UTC)
	if ref.tzinfo is None:
		ref = ref.replace(tzinfo=dt.UTC)
	delayed = ref.astimezone(dt.UTC) - dt.timedelta(minutes=45)
	target = delayed.replace(minute=0, second=0, microsecond=0)
	if target.hour in (0, 12) and ref - target < dt.timedelta(minutes=75):
		target -= dt.timedelta(hours=1)
	return target


def frame_times(target: dt.datetime) -> list[dt.datetime]:
	"""Return the 4 six-hourly frame times ending at target.

	Args:
		target: Target whole-hour UTC datetime.

	Returns:
		List of 4 UTC datetimes: [T-18h, T-12h, T-6h, T].
	"""
	utc = target.astimezone(dt.UTC)
	return [utc - dt.timedelta(hours=6 * (NFRAMES - 1 - idx)) for idx in range(NFRAMES)]


def nomads_candidates(target: dt.datetime, now: dt.datetime | None = None) -> list[NomadsFile]:
	"""Build candidate NOMADS BUFR URLs covering the 4 six-hourly windows ending at target.

	Args:
		target: Target UTC initialization hour.
		now: Current UTC time used to cap hourly RAP requests.

	Returns:
		Ordered list of candidate NomadsFile entries.
	"""
	ref_now = (now or dt.datetime.now(dt.UTC)).astimezone(dt.UTC)
	frames = frame_times(target)
	span_start = frames[0] - dt.timedelta(hours=3)
	span_end = frames[-1] + dt.timedelta(hours=3)

	items: list[NomadsFile] = []
	# 6-hourly global cycles overlapping (span_start, span_end].
	first_6h = span_start.replace(hour=(span_start.hour // 6) * 6, minute=0, second=0, microsecond=0)
	cur = first_6h
	while cur < span_end:
		if cur + dt.timedelta(hours=3) > span_start and cur <= ref_now:
			day = cur.strftime("%Y%m%d")
			hh = cur.strftime("%H")
			for stream in ("gdas", "gfs"):
				specs = (
					(f"{stream}.t{hh}z.prepbufr.nr", "prepbufr", "prepbufr"),
					(f"{stream}.t{hh}z.1bamua.tm00.bufr_d", "amsu", "amsua"),
					(f"{stream}.t{hh}z.1bmhs.tm00.bufr_d", "amsu", "mhs"),
					(f"{stream}.t{hh}z.atms.tm00.bufr_d", "atms", "atms"),
					(f"{stream}.t{hh}z.ahicsr.tm00.bufr_d", "ahi", "himawari"),
					(f"{stream}.t{hh}z.satwnd.tm00.bufr_d", "satwnd", "amv"),
				)
				for fname, kind, product in specs:
					rel = f"{stream}.{day}/{fname}"
					items.append(NomadsFile(url=f"{NOMADS_BASE}/{rel}", rel_path=rel, kind=kind, product=product))
		cur += dt.timedelta(hours=6)

	# Hourly RAP cycles overlapping [span_start, span_end).
	cur_h = span_start.replace(minute=0, second=0, microsecond=0)
	while cur_h < span_end and cur_h <= ref_now:
		day = cur_h.strftime("%Y%m%d")
		hh = cur_h.strftime("%H")
		specs = (
			(f"rap.t{hh}z.prepbufr.tm00.nr", "prepbufr", "prepbufr"),
			(f"rap.t{hh}z.1bamua.tm00.bufr_d", "amsu", "amsua"),
			(f"rap.t{hh}z.1bmhs.tm00.bufr_d", "amsu", "mhs"),
			(f"rap.t{hh}z.satwnd.tm00.bufr_d", "satwnd", "amv"),
		)
		for fname, kind, product in specs:
			rel = f"rap.{day}/{fname}"
			items.append(NomadsFile(url=f"{NOMADS_BASE}/{rel}", rel_path=rel, kind=kind, product=product))
		cur_h += dt.timedelta(hours=1)
	return items


def default_fetcher(url: str, dest: Path) -> None:
	"""Download a URL to dest using urllib (HTTP/1.1).

	Args:
		url: Source URL.
		dest: Destination file path.
	"""
	req = urllib.request.Request(url, headers={"User-Agent": "bbdop-live-nomads/0.1"})
	with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as handle:
		while chunk := resp.read(1024 * 256):
			handle.write(chunk)


@dataclasses.dataclass(frozen=True)
class CachedFile:
	"""A downloaded and cached BUFR file."""

	spec: NomadsFile
	path: Path


def download_nomads_files(
	items: Sequence[NomadsFile],
	cache_dir: Path,
	fetcher: Fetcher = default_fetcher,
) -> list[CachedFile]:
	"""Download and cache candidate NOMADS files, skipping missing (404) files.

	Args:
		items: Candidate NomadsFile entries.
		cache_dir: Local cache root directory.
		fetcher: Download callable.

	Returns:
		List of available CachedFile objects.
	"""
	available: list[CachedFile] = []
	for item in items:
		dest = cache_dir / item.rel_path
		if dest.is_file() and dest.stat().st_size > 0:
			available.append(CachedFile(spec=item, path=dest))
			continue
		dest.parent.mkdir(parents=True, exist_ok=True)
		tmp = dest.with_suffix(dest.suffix + ".part")
		try:
			fetcher(item.url, tmp)
		except urllib.error.HTTPError as exc:
			tmp.unlink(missing_ok=True)
			if exc.code == 404:
				continue
			raise
		except urllib.error.URLError:
			tmp.unlink(missing_ok=True)
			continue
		if tmp.is_file() and tmp.stat().st_size > 0:
			tmp.replace(dest)
			available.append(CachedFile(spec=item, path=dest))
		else:
			tmp.unlink(missing_ok=True)
	return available


def pixi_extractor(kind: str, bufr_path: Path, out_npz: Path) -> None:
	"""Run bufr_extract.py inside the pixi environment.

	Args:
		kind: Extractor kind (prepbufr, amsu, atms, ahi, or satwnd).
		bufr_path: Input BUFR file path.
		out_npz: Output NPZ file path.

	Raises:
		RuntimeError: If the pixi subprocess exits non-zero.
	"""
	pixi_python = REPO_ROOT / ".pixi" / "envs" / "default" / "bin" / "python"
	if pixi_python.is_file():
		cmd = [str(pixi_python), str(BUFR_EXTRACT_SCRIPT), kind, str(bufr_path), str(out_npz)]
	else:
		cmd = [
			PIXI_BIN,
			"run",
			"--manifest-path",
			str(REPO_ROOT / "pixi.toml"),
			"python",
			str(BUFR_EXTRACT_SCRIPT),
			kind,
			str(bufr_path),
			str(out_npz),
		]
	result = subprocess.run(cmd, capture_output=True, text=True, check=False)
	if result.returncode != 0:
		detail = (result.stderr or result.stdout).strip()
		raise RuntimeError(f"pixi extractor failed for {bufr_path.name}: {detail}")


def frame_and_cell_indices(
	times_epoch: np.ndarray,
	lats: np.ndarray,
	lons: np.ndarray,
	target: dt.datetime,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
	"""Map report timestamps and coordinates to (frame, row, col) and relative offsets.

	Args:
		times_epoch: Report times in epoch seconds.
		lats: Report latitudes in degrees north.
		lons: Report longitudes in degrees east.
		target: Target whole-hour UTC datetime.

	Returns:
		Tuple of (valid_mask, frame_idx, row_idx, col_idx, rel_time, rel_lat, rel_lon).
	"""
	frames = frame_times(target)
	f0_epoch = frames[0].timestamp()
	span_start = f0_epoch - HALF_FRAME_SECONDS
	valid = (
		np.isfinite(times_epoch)
		& np.isfinite(lats)
		& np.isfinite(lons)
		& (lats >= -90.0)
		& (lats <= 90.0)
		& (times_epoch >= span_start)
		& (times_epoch < span_start + NFRAMES * FRAME_SECONDS)
	)
	frame_idx = np.floor((np.where(valid, times_epoch, span_start) - span_start) / FRAME_SECONDS).astype(np.int64)
	frame_idx = np.clip(frame_idx, 0, NFRAMES - 1)

	row_idx = np.clip(np.rint((90.0 - np.where(valid, lats, 0.0)) / GRID_DEG).astype(np.int64), 0, NLAT - 1)
	lon_mod = np.mod(np.where(valid, lons, 0.0), 360.0)
	col_idx = np.mod(np.rint(lon_mod / GRID_DEG).astype(np.int64), NLON)

	frame_start = span_start + frame_idx * FRAME_SECONDS
	rel_time = ((times_epoch - frame_start) / FRAME_SECONDS).astype(np.float32)
	cell_lat = 90.0 - row_idx * GRID_DEG
	cell_lon = col_idx * GRID_DEG
	rel_lat = ((lats - cell_lat) / GRID_DEG).astype(np.float32)
	lon_diff = (lon_mod - cell_lon + 180.0) % 360.0 - 180.0
	rel_lon = (lon_diff / GRID_DEG).astype(np.float32)
	return valid, frame_idx, row_idx, col_idx, rel_time, rel_lat, rel_lon


def empty_store(names: Sequence[str], mask_names: Sequence[str] = ()) -> dict[str, np.ndarray]:
	"""Allocate the zeroed arrays of one product.

	Args:
		names: Float arrays to allocate.
		mask_names: Channels that also need a _has_data array.

	Returns:
		Arrays with shape (frame, latitude, longitude), including coverage_mask.
	"""
	shape = (NFRAMES, NLAT, NLON)
	out: dict[str, np.ndarray] = {name: np.zeros(shape, dtype=np.float32) for name in names}
	out["coverage_mask"] = np.zeros(shape, dtype=np.uint8)
	for name in mask_names:
		out[f"{name}_has_data"] = np.zeros(shape, dtype=np.uint8)
	return out


def concat_records(records: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
	"""Join the records of several files.

	Args:
		records: Record dictionaries with one row per report.

	Returns:
		One dictionary. A key that a file does not have is NaN for the rows of that file.
	"""
	sizes = [next(iter(rec.values())).shape[0] for rec in records]
	names = {name: None for rec in records for name in rec}
	return {
		name: np.concatenate([rec.get(name, np.full(size, np.nan)) for rec, size in zip(records, sizes, strict=True)])
		for name in names
	}


def first_rows(*keys: np.ndarray) -> np.ndarray:
	"""Find the first row of each distinct key.

	Args:
		*keys: Key columns of equal length.

	Returns:
		Sorted row indices.
	"""
	order = np.lexsort(keys[::-1])
	new = np.zeros(order.size, dtype=bool)
	new[:1] = True
	for key in keys:
		new[1:] |= key[order][1:] != key[order][:-1]
	return np.sort(order[new])


@dataclasses.dataclass(frozen=True)
class CellReports:
	"""Reports with their grid cell and their position in it."""

	rows: np.ndarray
	cell: np.ndarray
	rel_time: np.ndarray
	rel_lat: np.ndarray
	rel_lon: np.ndarray

	def take(self, index: np.ndarray) -> CellReports:
		"""Select reports.

		Args:
			index: Boolean mask or row indices.

		Returns:
			The selected reports.
		"""
		return CellReports(*(getattr(self, field.name)[index] for field in dataclasses.fields(self)))


def locate_reports(time: np.ndarray, lat: np.ndarray, lon: np.ndarray, target: dt.datetime) -> CellReports:
	"""Assign reports to grid cells and drop the reports outside the four windows.

	Args:
		time: Report times in epoch seconds.
		lat: Latitudes in degrees north.
		lon: Longitudes in degrees east.
		target: Target whole-hour UTC datetime.

	Returns:
		The located reports. The field rows gives their index in the input.
	"""
	valid, f, r, c, rel_time, rel_lat, rel_lon = frame_and_cell_indices(time, lat, lon, target)
	cell = np.ravel_multi_index((f, r, c), (NFRAMES, NLAT, NLON))
	return CellReports(np.arange(valid.size), cell, rel_time, rel_lat, rel_lon).take(valid)


def write_mean(array: np.ndarray, cell: np.ndarray, data: np.ndarray, mask: np.ndarray | None = None) -> None:
	"""Write the mean of the finite values in each cell.

	Args:
		array: Destination with shape (frame, latitude, longitude).
		cell: Flat cell index of each value.
		data: Values to average.
		mask: Optional _has_data array to set where a mean exists.
	"""
	ok = np.isfinite(data)
	count = np.bincount(cell[ok], minlength=array.size)
	total = np.bincount(cell[ok], weights=data[ok], minlength=array.size)
	filled = np.flatnonzero(count)
	array.reshape(-1)[filled] = total[filled] / count[filled]
	if mask is not None:
		mask.reshape(-1)[filled] = 1


def write_position(store: dict[str, np.ndarray], reports: CellReports, suffix: str = "") -> None:
	"""Write the mean time and position of the reports in each cell.

	Args:
		store: Product arrays.
		reports: Reports that form the cell values.
		suffix: Group suffix of the array names, such as "_SHIP".
	"""
	write_mean(store[f"relative_time{suffix}"], reports.cell, reports.rel_time)
	write_mean(store[f"relative_latitude{suffix}"], reports.cell, reports.rel_lat)
	write_mean(store[f"relative_longitude{suffix}"], reports.cell, reports.rel_lon)


def write_count(array: np.ndarray, cell: np.ndarray) -> None:
	"""Write the number of reports in each cell.

	Args:
		array: Destination with shape (frame, latitude, longitude).
		cell: Flat cell index of each report.
	"""
	array.reshape(-1)[:] = np.bincount(cell, minlength=array.size)


def nearest_station_reports(rec: Mapping[str, np.ndarray], reports: CellReports) -> tuple[CellReports, np.ndarray]:
	"""Keep one mass report and one wind report per station and window, the ones nearest the window centre.

	Args:
		rec: Prepbufr records.
		reports: Located reports.

	Returns:
		The selected reports, and a mask with one true value per station and window.
	"""
	ordered = reports.take(np.argsort(np.abs(reports.rel_time - 0.5), kind="stable"))
	lat = np.rint(rec["lat"][ordered.rows] * 100)
	lon = np.rint(rec["lon"][ordered.rows] % 360 * 100)
	is_wind = rec["typ"][ordered.rows] >= WIND_REPORT_TYPE
	keep = first_rows(ordered.cell, lat, lon, is_wind)
	kept = ordered.take(keep)
	station = np.zeros(keep.size, dtype=bool)
	station[first_rows(kept.cell, lat[keep], lon[keep])] = True
	return kept, station


def grid_surface(rec: Mapping[str, np.ndarray], target: dt.datetime) -> dict[str, np.ndarray]:
	"""Average the land stations in each cell.

	Args:
		rec: Prepbufr records.
		target: Target whole-hour UTC datetime.

	Returns:
		Arrays of the surface product.
	"""
	val_names = ("PRES", "TMDB", "TMDP", "U", "V")
	meta_names = ("SELV", "n_obs", "relative_time", "relative_latitude", "relative_longitude")
	store = empty_store((*val_names, *meta_names), mask_names=val_names)
	reports = locate_reports(rec["time"], rec["lat"], rec["lon"], target)
	# PREPBUFR can supply a pressure calculated at the missing elevation of 9999 m.
	elevation = rec["elv"][reports.rows]
	usable = np.isfinite(elevation) & (elevation != MISSING_ELEVATION_M)
	reports, station = nearest_station_reports(rec, reports.take((rec["kind"][reports.rows] == 0) & usable))
	write_position(store, reports)
	write_count(store["n_obs"], reports.cell[station])
	store["coverage_mask"][store["n_obs"] > 0] = 1
	elevation = rec["elv"][reports.rows] / 1000.0
	write_mean(store["SELV"], reports.cell, elevation)
	# Where stations report pressure, their mean elevation must match their mean pressure.
	has_pressure = np.isfinite(rec["pob"][reports.rows]) & (rec["typ"][reports.rows] < WIND_REPORT_TYPE)
	write_mean(store["SELV"], reports.cell, np.where(has_pressure, elevation, np.nan))
	for name, key, scale, offset in (
		("PRES", "pob", 100.0, 0.0),
		("TMDB", "tob", 1.0, 273.15),
		("TMDP", "tdo", 1.0, 273.15),
		("U", "uob", 1.0, 0.0),
		("V", "vob", 1.0, 0.0),
	):
		data = rec[key][reports.rows] * scale + offset
		if key == "pob":  # The wind report repeats the pressure.
			data = np.where(rec["typ"][reports.rows] < WIND_REPORT_TYPE, data, np.nan)
		write_mean(store[name], reports.cell, data, store[f"{name}_has_data"])
	return store


def grid_upper(rec: Mapping[str, np.ndarray], target: dt.datetime) -> dict[str, np.ndarray]:
	"""Place one balloon launch in each cell.

	The launch with the most data at the model levels wins. A level without data keeps the launch position, because
	the model reads the difference as balloon drift.

	Args:
		rec: Prepbufr records.
		target: Target whole-hour UTC datetime.

	Returns:
		Arrays of the upper product.
	"""
	val_names: list[str] = []
	meta_names = ["SELV", "relative_time", "relative_latitude", "relative_longitude"]
	for p in UPPER_LEVELS_PA:
		val_names.extend((f"GP10_PRLC{p}", f"TMDB_PRLC{p}", f"U_PRLC{p}", f"V_PRLC{p}"))
		if p in UPPER_DEWPOINT_PA:
			val_names.append(f"TMDP_PRLC{p}")
		meta_names.extend((f"relative_time_P{p}", f"relative_latitude_P{p}", f"relative_longitude_P{p}"))
	store = empty_store((*val_names, *meta_names), mask_names=val_names)

	launch_time, launch_lat, launch_lon = (rec.get(f"launch_{axis}", rec[axis]) for axis in ("time", "lat", "lon"))
	reports = locate_reports(launch_time, launch_lat, launch_lon, target)
	levels = np.rint(rec["pob"][reports.rows] * 100.0)
	reports = reports.take((rec["kind"][reports.rows] == 1) & np.isin(levels, UPPER_LEVELS_PA))
	if not reports.rows.size:
		return store
	fields = np.column_stack([rec[key][reports.rows] for key in ("zob", "tob", "tdo", "uob", "vob")])
	place = np.column_stack(
		[reports.cell, np.rint(launch_lat[reports.rows] * 100), np.rint(launch_lon[reports.rows] % 360 * 100)]
	)
	_, first, site = np.unique(place, axis=0, return_index=True, return_inverse=True)
	site = site.ravel()
	amount = np.bincount(site, weights=np.isfinite(fields).sum(axis=1))
	best = np.lexsort((-amount, reports.cell[first]))
	winners = best[first_rows(reports.cell[first][best])]
	reports = reports.take(np.isin(site, winners))

	heads = reports.take(first_rows(reports.cell))
	for name, data in (("time", heads.rel_time), ("latitude", heads.rel_lat), ("longitude", heads.rel_lon)):
		store[f"relative_{name}"].reshape(-1)[heads.cell] = data
		for p in UPPER_LEVELS_PA:
			store[f"relative_{name}_P{p}"].reshape(-1)[heads.cell] = data
	store["coverage_mask"].reshape(-1)[heads.cell] = 1
	write_mean(store["SELV"], heads.cell, rec["elv"][heads.rows] / 1000.0)

	levels = np.rint(rec["pob"][reports.rows] * 100.0)
	frame, row, col = np.unravel_index(reports.cell, (NFRAMES, NLAT, NLON))
	window_start = target.timestamp() - (NFRAMES - 1 - frame) * FRAME_SECONDS - HALF_FRAME_SECONDS
	lon_offset = (rec["lon"][reports.rows] - col * GRID_DEG + 180.0) % 360.0 - 180.0
	drift = {
		"time": (rec["time"][reports.rows] - window_start) / FRAME_SECONDS,
		"latitude": (rec["lat"][reports.rows] - (90.0 - row * GRID_DEG)) / GRID_DEG,
		"longitude": lon_offset / GRID_DEG,
	}
	sources = {
		"GP10": rec["zob"] * 9.80665,
		"TMDB": rec["tob"] + 273.15,
		"TMDP": rec["tdo"] + 273.15,
		"U": rec["uob"],
		"V": rec["vob"],
	}
	for p in UPPER_LEVELS_PA:
		at_level = np.flatnonzero(levels == p)
		at_level = at_level[first_rows(reports.cell[at_level])]
		for name, data in drift.items():
			store[f"relative_{name}_P{p}"].reshape(-1)[reports.cell[at_level]] = data[at_level]
		for name, source in sources.items():
			if f"{name}_PRLC{p}" not in store:
				continue
			data = source[reports.rows]
			finite = np.flatnonzero((levels == p) & np.isfinite(data))
			finite = finite[first_rows(reports.cell[finite])]
			store[f"{name}_PRLC{p}"].reshape(-1)[reports.cell[finite]] = data[finite]
			store[f"{name}_PRLC{p}_has_data"].reshape(-1)[reports.cell[finite]] = 1
	return store


def grid_aircraft(rec: Mapping[str, np.ndarray], target: dt.datetime) -> dict[str, np.ndarray]:
	"""Average the aircraft reports in each cell and pressure layer.

	Args:
		rec: Prepbufr records.
		target: Target whole-hour UTC datetime.

	Returns:
		Arrays of the aircraft product.
	"""
	layers = AIRCRAFT_LEVELS_HPA.astype(int)
	val_names = [f"{name}_L{p}" for p in layers for name in ("TMDB", "U", "V")]
	position = ("relative_time", "relative_latitude", "relative_longitude")
	meta_names = ["n_obs", *position, *(f"{name}_L{p}" for p in layers for name in ("dlnp", *position))]
	store = empty_store((*val_names, *meta_names), mask_names=val_names)
	reports = locate_reports(rec["time"], rec["lat"], rec["lon"], target)
	has_data = np.isfinite(np.column_stack([rec[key] for key in ("tob", "uob")])).any(axis=1)
	usable = np.isin(rec["kind"], (2, 3)) & (rec["pob"] > 0.0) & has_data
	reports = reports.take(usable[reports.rows])
	keys = [
		reports.cell,
		np.rint(rec["time"][reports.rows]),
		np.rint(rec["lat"][reports.rows] * 100),
		np.rint(rec["lon"][reports.rows] % 360 * 100),
		np.rint(rec["pob"][reports.rows]),
	]
	unique = reports.take(first_rows(*keys))
	reports = reports.take(first_rows(*keys, rec["typ"][reports.rows] >= WIND_REPORT_TYPE))
	write_count(store["n_obs"], unique.cell)
	store["coverage_mask"][store["n_obs"] > 0] = 1
	write_position(store, unique)

	log_p = np.log(rec["pob"][reports.rows])
	layer = np.argmin(np.abs(log_p[:, None] - AIRCRAFT_LOG_P[None, :]), axis=1)
	for idx, p in enumerate(layers):
		in_layer = layer == idx
		part = reports.take(in_layer)
		write_position(store, part, f"_L{p}")
		write_mean(store[f"dlnp_L{p}"], part.cell, log_p[in_layer] - AIRCRAFT_LOG_P[idx])
		for name, data in (("TMDB", rec["tob"] + 273.15), ("U", rec["uob"]), ("V", rec["vob"])):
			write_mean(store[f"{name}_L{p}"], part.cell, data[part.rows], store[f"{name}_L{p}_has_data"])
	return store


def grid_marine(rec: Mapping[str, np.ndarray], target: dt.datetime) -> dict[str, np.ndarray]:
	"""Average the ships and the buoys in each cell as separate groups.

	Coastal and platform stations count as ships, as in the training data.

	Args:
		rec: Prepbufr records.
		target: Target whole-hour UTC datetime.

	Returns:
		Arrays of the marine product.
	"""
	kinds = ("SHIP", "BUOY")
	position = ("relative_time", "relative_latitude", "relative_longitude")
	val_names = [f"{name}_{kind}" for kind in kinds for name in ("PMSL", "TMDB", "TMDP", "SST", "U", "V")]
	meta_names = ["is_moored_BUOY", "n_obs", *position]
	meta_names += [f"{name}_{kind}" for kind in kinds for name in ("is_bufr", "n_obs", *position)]
	store = empty_store((*val_names, *meta_names), mask_names=val_names)
	reports = locate_reports(rec["time"], rec["lat"], rec["lon"], target)
	reports, station = nearest_station_reports(rec, reports.take(rec["kind"][reports.rows] == 4))
	write_position(store, reports)
	write_count(store["n_obs"], reports.cell[station])
	store["coverage_mask"][store["n_obs"] > 0] = 1

	t29 = rec.get("t29", np.full(rec["kind"].size, np.nan))
	is_mass = rec["typ"] < WIND_REPORT_TYPE
	# Station pressure can stand in for sea-level pressure only near sea level.
	station_pressure = np.where(rec["elv"] <= MAX_SEA_LEVEL_ELEVATION_M, rec["pob"], np.nan)
	pressure = np.where(np.isfinite(rec["pmo"]), rec["pmo"], station_pressure)
	sources = {
		"PMSL": np.where(is_mass, pressure * 100.0, np.nan),
		"TMDB": rec["tob"] + 273.15,
		"TMDP": rec["tdo"] + 273.15,
		"SST": np.where(rec["sst"] >= SEAWATER_FREEZING_K, rec["sst"], np.nan),
		"U": rec["uob"],
		"V": rec["vob"],
	}
	is_buoy = np.isin(t29[reports.rows], (*MOORED_BUOY_T29, *DRIFTING_BUOY_T29))
	for kind, selected in (("SHIP", ~is_buoy), ("BUOY", is_buoy)):
		part = reports.take(selected)
		write_position(store, part, f"_{kind}")
		write_count(store[f"n_obs_{kind}"], part.cell[station[selected]])
		flags: dict[str, tuple[int, ...]] = {f"is_bufr_{kind}": BUFR_MARINE_T29}
		if kind == "BUOY":
			flags["is_moored_BUOY"] = MOORED_BUOY_T29
		for name, codes in flags.items():
			write_mean(store[name], part.cell, np.isin(t29[part.rows], codes).astype(np.float64))
			store[name][:] = store[name] >= 0.5
		for name, data in sources.items():
			write_mean(store[f"{name}_{kind}"], part.cell, data[part.rows], store[f"{name}_{kind}_has_data"])
	return store


def grid_prepbufr_records(rec: Mapping[str, np.ndarray], target: dt.datetime) -> dict[str, dict[str, np.ndarray]]:
	"""Grid extracted prepbufr records into surface, upper, aircraft, and marine stores.

	Args:
		rec: Extracted prepbufr record dictionary.
		target: Target whole-hour UTC datetime.

	Returns:
		Mapping from product name to gridded array dictionary.
	"""
	return {
		"surface": grid_surface(rec, target),
		"upper": grid_upper(rec, target),
		"aircraft": grid_aircraft(rec, target),
		"marine": grid_marine(rec, target),
	}


SWATH_PRODUCTS: dict[str, tuple[int, str, tuple[str, ...], dict[int, str]]] = {
	"amsua": (15, "TMBR", ("SAZA", "SOZA", "SOLAZI", "BEARAZ"), AMSU_SAID_FLAGS),
	"atms": (22, "TMBR", ("SAZA", "SOZA", "SOLAZI", "BEARAZ"), ATMS_SAID_FLAGS),
	"mhs": (
		5,
		"TMBR",
		("SAZA", "SOZA", "SOLAZI", "BEARAZ"),
		{said: flag for said, flag in AMSU_SAID_FLAGS.items() if said not in (206, 207)},
	),
	"himawari": (10, "TMBRST", ("SAZA", "SOZA"), AHI_SAID_FLAGS),
}


def grid_swath_records(rec: Mapping[str, np.ndarray], target: dt.datetime, product: str) -> dict[str, np.ndarray]:
	"""Average the reports of one satellite in each cell. The satellite with the most reports wins.

	Args:
		rec: Extracted swath dictionary with 'head' and 'tmb'.
		target: Target whole-hour UTC datetime.
		product: Product name ('amsua', 'atms', 'mhs', or 'himawari').

	Returns:
		Gridded array dictionary for the product.
	"""
	n_ch, prefix, angles, said_map = SWATH_PRODUCTS[product]
	val_names = [f"{prefix}_{idx:05d}" for idx in range(1, n_ch + 1)]
	meta_names = [
		"n_obs",
		"relative_time",
		"relative_latitude",
		"relative_longitude",
		*[f"{trig}_{angle}" for angle in angles for trig in ("sin", "cos")],
		*said_map.values(),
	]
	store = empty_store((*val_names, *meta_names), mask_names=val_names)
	head, tmb = rec["head"], rec["tmb"]
	reports = locate_reports(head[:, 0], head[:, 1], head[:, 2], target)
	reports = reports.take(np.isin(head[reports.rows, 3], list(said_map)))
	if not reports.rows.size:
		return store
	time, lat, lon, said = head[reports.rows, :4].T
	unique = first_rows(np.rint(time), np.rint(lat * 100), np.rint(lon * 100), said)
	reports, said = reports.take(unique), said[unique]

	pairs, pair, count = np.unique(
		np.column_stack([reports.cell, said]), axis=0, return_inverse=True, return_counts=True
	)
	order = np.lexsort((-count, pairs[:, 0]))
	winners = order[first_rows(pairs[order, 0])]
	selected = np.isin(pair.ravel(), winners)
	reports, said = reports.take(selected), said[selected]

	write_count(store["n_obs"], reports.cell)
	store["coverage_mask"][store["n_obs"] > 0] = 1
	write_position(store, reports)
	for idx, name in enumerate(val_names):
		write_mean(store[name], reports.cell, tmb[reports.rows, idx], store[f"{name}_has_data"])
	for idx, angle in enumerate(angles):
		radians = np.radians(head[reports.rows, 4 + idx])
		sine, cosine = store[f"sin_{angle}"], store[f"cos_{angle}"]
		write_mean(sine, reports.cell, np.sin(radians))
		write_mean(cosine, reports.cell, np.cos(radians))
		length = np.hypot(sine, cosine)
		np.divide(sine, length, out=sine, where=length > 0)
		np.divide(cosine, length, out=cosine, where=length > 0)
	for said_id, flag in said_map.items():
		store[flag].reshape(-1)[reports.cell[said == said_id]] = 1.0
	return store


def grid_satwnd_records(rec: Mapping[str, np.ndarray], target: dt.datetime) -> dict[str, np.ndarray]:
	"""Average the satellite winds of each band in each cell.

	Args:
		rec: Extracted satwnd dictionary.
		target: Target whole-hour UTC datetime.

	Returns:
		Gridded array dictionary for amv.
	"""
	bands = tuple(AMV_BANDS.values())
	position = ("relative_time", "relative_latitude", "relative_longitude")
	val_names = [f"{axis}_{band}" for band in bands for axis in ("U", "V")]
	meta_names = [
		"n_obs",
		*position,
		*(f"{name}_{band}" for band in bands for name in ("is_polar", "n_obs", *position)),
	]
	store = empty_store((*val_names, *meta_names), mask_names=val_names)
	reports = locate_reports(rec["time"], rec["lat"], rec["lon"], target)
	write_count(store["n_obs"], reports.cell)
	store["coverage_mask"][store["n_obs"] > 0] = 1
	write_position(store, reports)

	direction = np.radians(rec["wdir"][reports.rows])
	speed = rec["wspd"][reports.rows]
	is_polar = np.isin(rec["said"][reports.rows], POLAR_AMV_SAIDS).astype(np.float64)
	codes = rec["swcm"][reports.rows]
	codes = np.where(np.isin(codes, list(AMV_BANDS)), codes, 1)
	for code, band in AMV_BANDS.items():
		in_band = codes == code
		part = reports.take(in_band)
		write_count(store[f"n_obs_{band}"], part.cell)
		write_position(store, part, f"_{band}")
		write_mean(store[f"is_polar_{band}"], part.cell, is_polar[in_band])
		store[f"is_polar_{band}"][:] = store[f"is_polar_{band}"] >= 0.5
		u_wind, v_wind = -speed * np.sin(direction), -speed * np.cos(direction)
		write_mean(store[f"U_{band}"], part.cell, u_wind[in_band], store[f"U_{band}_has_data"])
		write_mean(store[f"V_{band}"], part.cell, v_wind[in_band], store[f"V_{band}_has_data"])
	return store


def write_live_obs_stores(
	out_dir: Path,
	target: dt.datetime,
	product_arrays: Mapping[str, Mapping[str, np.ndarray]],
	template_dir: Path = DEMO_OBS_DIR,
) -> dict[str, dict[str, int]]:
	"""Write all 15 Zarr v3 observation stores using template schemas from demo stores.

	Args:
		out_dir: Output directory for <product>.zarr stores.
		target: Target UTC initialization hour.
		product_arrays: Mapping from product name to gridded array dictionary.
		template_dir: Directory containing reference demo *.zarr stores.

	Returns:
		Per-product summary with valid_cells and frames_with_data counts.
	"""
	out_dir.mkdir(parents=True, exist_ok=True)
	times_ns = np.array(
		[np.datetime64(t.replace(tzinfo=None), "ns") for t in frame_times(target)], dtype="datetime64[ns]"
	)
	lats = np.linspace(90.0, -90.0, NLAT, dtype=np.float32)
	lons = (np.arange(NLON, dtype=np.float32) * GRID_DEG).astype(np.float32)
	summary: dict[str, dict[str, int]] = {}

	for tmpl_path in sorted(template_dir.glob("*.zarr")):
		product = tmpl_path.stem
		tmpl_group = zarr.open_group(str(tmpl_path), mode="r")
		dest_group = zarr.open_group(str(out_dir / tmpl_path.name), mode="w", zarr_format=3)
		provided = product_arrays.get(product, {})

		t_arr = dest_group.create_array("time", data=times_ns, overwrite=True)
		t_arr.attrs["units"] = "datetime64[ns]"
		t_arr.attrs["long_name"] = "frame time t (centre of the 6 h window)"
		dest_group.create_array("latitude", data=lats, overwrite=True)
		dest_group.create_array("longitude", data=lons, overwrite=True)

		cov = provided.get("coverage_mask")
		has_data = np.array(
			[int(cov[idx].any()) if cov is not None else 0 for idx in range(NFRAMES)],
			dtype=np.uint8,
		)
		dest_group.create_array("has_data", data=has_data, overwrite=True)

		for key in sorted(tmpl_group.array_keys()):
			if key == "time":
				continue
			tmpl_arr = tmpl_group[key]
			assert isinstance(tmpl_arr, zarr.Array)
			dtype = tmpl_arr.dtype
			arr_data = provided.get(key)
			if arr_data is None:
				arr_data = np.zeros((NFRAMES, NLAT, NLON), dtype=dtype)
			else:
				arr_data = np.asarray(arr_data, dtype=dtype)
			dest_group.create_array(key, data=arr_data, overwrite=True)

		summary[product] = {
			"valid_cells": int(cov.sum()) if cov is not None else 0,
			"frames_with_data": int(has_data.sum()),
		}
	return summary


def build_live_obs(
	target: dt.datetime,
	out_dir: Path,
	cache_dir: Path = DEFAULT_CACHE_DIR,
	template_dir: Path = DEMO_OBS_DIR,
	fetcher: Fetcher = default_fetcher,
	extractor: Extractor = pixi_extractor,
	now: dt.datetime | None = None,
) -> dict[str, dict[str, dict[str, int]]]:
	"""Download live NOMADS BUFR data, extract, grid, and write 15 Zarr v3 stores.

	Args:
		target: Target whole-hour UTC datetime.
		out_dir: Output directory for the 15 <product>.zarr stores.
		cache_dir: Local NOMADS download and NPZ cache directory.
		template_dir: Directory with demo *.zarr stores used as schema templates.
		fetcher: Download callable.
		extractor: BUFR extraction callable.
		now: Reference UTC timestamp.

	Returns:
		Summary dictionary containing per-product valid cell and frame counts.
	"""
	candidates = nomads_candidates(target, now=now)
	cached_files = download_nomads_files(candidates, cache_dir, fetcher=fetcher)
	# Prefer GDAS over GFS for the same (cycle, product) when both are present.
	gdas_keys = {
		(item.spec.rel_path.split(".")[1].split("/")[0], item.spec.rel_path.split(".")[2], item.spec.product)
		for item in cached_files
		if item.spec.rel_path.startswith("gdas.")
	}
	selected: list[CachedFile] = []
	for item in cached_files:
		if item.spec.rel_path.startswith("gfs."):
			parts = item.spec.rel_path.split(".")
			if (parts[1].split("/")[0], parts[2], item.spec.product) in gdas_keys:
				continue
		selected.append(item)

	npz_dir = cache_dir / EXTRACT_CACHE
	npz_dir.mkdir(parents=True, exist_ok=True)

	tasks: list[tuple[CachedFile, Path]] = []
	for item in selected:
		tag = item.spec.rel_path.replace("/", "_")
		out_npz = npz_dir / f"{tag}.{item.spec.product}.npz"
		tasks.append((item, out_npz))

	def extract_one(pair: tuple[CachedFile, Path]) -> Path:
		item, out_npz = pair
		if not out_npz.is_file() or out_npz.stat().st_size == 0:
			extractor(item.spec.kind, item.path, out_npz)
		return out_npz

	with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
		list(pool.map(extract_one, tasks))

	# Global files come before RAP files, so a report in both keeps its global version.
	records: dict[tuple[str, str], list[dict[str, np.ndarray]]] = {}
	for item, out_npz in tasks:
		with np.load(out_npz) as npz:
			records.setdefault((item.spec.kind, item.spec.product), []).append({k: npz[k] for k in npz.files})
	product_arrays: dict[str, dict[str, np.ndarray]] = {}
	for (kind, product), parts in records.items():
		if kind == "prepbufr":
			product_arrays.update(grid_prepbufr_records(concat_records(parts), target))
		elif kind == "satwnd":
			product_arrays["amv"] = grid_satwnd_records(concat_records(parts), target)
		else:
			product_arrays[product] = grid_swath_records(concat_records(parts), target, product=product)

	summary = write_live_obs_stores(out_dir, target, product_arrays, template_dir=template_dir)
	return {"products": summary}


def build_parser() -> argparse.ArgumentParser:
	"""Build CLI parser for live_nomads.

	Returns:
		Configured ArgumentParser.
	"""
	parser = argparse.ArgumentParser(prog="bbdop-live-nomads", description="Grid live NOMADS BUFR into Zarr v3.")
	parser.add_argument("--init", default=None, help="Target UTC hour YYYY-MM-DDTHH (default: now - 45 min).")
	parser.add_argument("--out", required=True, help="Output directory for 15 Zarr v3 stores.")
	parser.add_argument("--cache", default=str(DEFAULT_CACHE_DIR), help="NOMADS cache directory.")
	return parser


def main(argv: Sequence[str] | None = None) -> int:
	"""Run the live NOMADS observation gridder CLI.

	Args:
		argv: Optional argument list.

	Returns:
		Exit code 0 on success.
	"""
	args = build_parser().parse_args(argv)
	target = dt.datetime.strptime(args.init, "%Y-%m-%dT%H").replace(tzinfo=dt.UTC) if args.init else target_utc_hour()
	summary = build_live_obs(target=target, out_dir=Path(args.out), cache_dir=Path(args.cache))
	for name, stats in sorted(summary["products"].items()):
		print(f"{name}: valid_cells={stats['valid_cells']} frames={stats['frames_with_data']}")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
