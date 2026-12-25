"""Regional and high-resolution xarray decoding from latent weather states."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr
from bbpop import channels, data
from bbpop.forecast import Forecast


@dataclasses.dataclass(frozen=True)
class BoundingBox:
	"""Geographic latitude and longitude bounds in degrees.

	Attributes:
		lat_min: Southern latitude boundary in degrees (-90 to 90).
		lat_max: Northern latitude boundary in degrees (-90 to 90).
		lon_min: Western longitude boundary in degrees.
		lon_max: Eastern longitude boundary in degrees.
	"""

	lat_min: float
	lat_max: float
	lon_min: float
	lon_max: float


CONUS_BBOX = BoundingBox(lat_min=24.0, lat_max=50.0, lon_min=-125.0, lon_max=-66.0)


def build_regular_grid(
	bbox: BoundingBox,
	resolution_deg: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
	"""Construct 1D north-to-south latitude and west-to-east longitude arrays.

	Args:
		bbox: Geographic bounding box to cover.
		resolution_deg: Grid spacing in degrees.

	Returns:
		Tuple of (latitudes, longitudes) as float64 numpy arrays.

	Raises:
		ValueError: If resolution_deg is not positive or bounds are inverted.
	"""
	if resolution_deg <= 0.0:
		raise ValueError(f"resolution_deg must be positive, got {resolution_deg}")
	if bbox.lat_max < bbox.lat_min:
		raise ValueError(f"lat_max ({bbox.lat_max}) must be >= lat_min ({bbox.lat_min})")
	if bbox.lon_max < bbox.lon_min:
		raise ValueError(f"lon_max ({bbox.lon_max}) must be >= lon_min ({bbox.lon_min})")
	n_lat = int(np.floor(round((bbox.lat_max - bbox.lat_min) / resolution_deg, 9))) + 1
	n_lon = int(np.floor(round((bbox.lon_max - bbox.lon_min) / resolution_deg, 9))) + 1
	latitudes = bbox.lat_max - np.arange(n_lat, dtype=np.float64) * resolution_deg
	longitudes = bbox.lon_min + np.arange(n_lon, dtype=np.float64) * resolution_deg
	return latitudes, longitudes


TERRAIN_PATH = Path(__file__).resolve().parents[2] / "assets" / "terrain_conus_0.25deg.zarr"


def terrain_height(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
	"""Read the GFS 0.25 degree terrain nearest to each point of a grid.

	The model falls back to 1.5 degree terrain without this. That moves station pressure by up to 200 hPa in mountains.

	Args:
		latitudes: 1D latitudes in degrees north, inside CONUS_BBOX.
		longitudes: 1D longitudes in degrees east, inside CONUS_BBOX.

	Returns:
		Heights in km with shape (latitude, longitude).
	"""
	terrain = xr.open_zarr(TERRAIN_PATH)["HGT"].load()
	return terrain.sel(latitude=latitudes, longitude=longitudes, method="nearest").values / 1000.0


def build_decode_times(init_time: np.datetime64, n_steps: int, interval_hours: int = 6) -> np.ndarray:
	"""Build the valid times to decode for a forecast.

	The decoder accepts any time from init + 3 h to init + 6 * n_steps h.

	Args:
		init_time: Initialization time of the forecast.
		n_steps: Number of 6-hour steps in the forecast.
		interval_hours: Spacing of the output times in hours. The value 6 gives one time per step.

	Returns:
		A datetime64 array of valid times.

	Raises:
		ValueError: If interval_hours is below 1 or above the forecast length.
	"""
	if not 1 <= interval_hours <= 6 * n_steps:
		raise ValueError(f"interval_hours must be in [1, {6 * n_steps}], got {interval_hours}")
	init = np.datetime64(init_time, "ns")
	if interval_hours == 6:
		return init + np.arange(1, n_steps + 1) * np.timedelta64(6, "h")
	return init + np.arange(3, 6 * n_steps + 1, interval_hours) * np.timedelta64(1, "h")


def decode_regional_grid(
	fc: Forecast,
	product: str,
	bbox: BoundingBox = CONUS_BBOX,
	resolution_deg: float = 0.25,
	times: np.ndarray | None = None,
	group: str | None = None,
	obs_noise: bool = False,
	elevation_km: np.ndarray | None = None,
) -> xr.Dataset:
	"""Decode a forecast product onto a regional regular grid as an xarray Dataset.

	Args:
		fc: Forecast instance holding latent states on the CPU.
		product: Product name to decode (for example surface or upper).
		bbox: Geographic bounding box to decode. Defaults to CONUS_BBOX.
		resolution_deg: Target grid spacing in degrees. Defaults to 0.25.
		times: Optional 1D array of valid times to decode. Defaults to fc.valid_times.
		group: Optional subgroup name for grouped products such as aircraft.
		obs_noise: Whether to add learned BB-POP observation noise.
		elevation_km: Optional station elevation in km at each (latitude, longitude) point.

	Returns:
		An xarray Dataset with dims (member, time, latitude, longitude).
	"""
	latitudes, longitudes = build_regular_grid(bbox, resolution_deg=resolution_deg)
	lat2d, lon2d = np.meshgrid(latitudes, longitudes, indexing="ij")
	lat_flat = lat2d.ravel()
	lon_flat = lon2d.ravel()
	valid_times = fc.valid_times if times is None else np.asarray(times, dtype="datetime64[ns]")
	n_lat, n_lon = latitudes.size, longitudes.size

	meta: dict[str, Any] = {} if elevation_km is None else {"SELV": elevation_km.ravel()}
	per_time: list[dict[str, np.ndarray]] = []
	for valid_time in valid_times:
		decoded = fc.decode(
			product,
			lat=lat_flat,
			lon=lon_flat,
			time=valid_time,
			group=group,
			obs_noise=obs_noise,
			**meta,
		)
		per_time.append({k: v.reshape(fc.members, n_lat, n_lon) for k, v in decoded.items()})

	var_names = list(per_time[0].keys())
	data_vars: dict[str, tuple[tuple[str, str, str, str], np.ndarray, dict[str, str]]] = {}
	known_product = channels.has_product(product)
	for name in var_names:
		stacked = np.stack([step_out[name] for step_out in per_time], axis=1).astype(np.float32)
		var_attrs = channels.attrs(product, name) if known_product and channels.rule(product, name) is not None else {}
		data_vars[name] = (("member", "time", "latitude", "longitude"), stacked, var_attrs)

	return xr.Dataset(
		data_vars=data_vars,
		coords={
			"member": np.arange(fc.members),
			"time": valid_times,
			"latitude": latitudes,
			"longitude": longitudes,
		},
		attrs={
			"init_time": str(np.datetime64(fc.init_time, "s")),
			"model": fc.model.name,
			"product": product,
			"resolution_deg": float(resolution_deg),
			"bbox": f"{bbox.lat_min},{bbox.lat_max},{bbox.lon_min},{bbox.lon_max}",
		},
	)


GEOPOTENTIAL_G = 9.80665

FIELD_SOURCES: dict[str, tuple[str, str, str, str]] = {
	"TMDB": ("surface", "TMDB", "K", "2m air temperature"),
	"TMDP": ("surface", "TMDP", "K", "2m dew-point temperature"),
	"PRES": ("surface", "PRES", "Pa", "surface station pressure"),
	"U10": ("surface", "U", "m s-1", "10m eastward wind"),
	"V10": ("surface", "V", "m s-1", "10m northward wind"),
	"PMSL": ("marine", "PMSL_BUOY", "Pa", "mean sea-level pressure"),
	"SST": ("marine", "SST_BUOY", "K", "sea-surface temperature"),
	"GOES_IR": ("goes", "TMBRST_allsky_00007", "K", "synthetic GOES 10.3 um clean IR brightness temperature"),
	"GOES_WV": (
		"goes",
		"TMBRST_allsky_00002",
		"K",
		"synthetic GOES 6.2 um upper-level water vapor brightness temperature",
	),
	"T850": ("upper", "TMDB_PRLC85000", "K", "850 hPa air temperature"),
	"TD850": ("upper", "TMDP_PRLC85000", "K", "850 hPa dew-point temperature"),
	"TD700": ("upper", "TMDP_PRLC70000", "K", "700 hPa dew-point temperature"),
	"Z500": ("upper", "GP10_PRLC50000", "m", "500 hPa geopotential height"),
	"U250": ("upper", "U_PRLC25000", "m s-1", "250 hPa eastward wind"),
	"V250": ("upper", "V_PRLC25000", "m s-1", "250 hPa northward wind"),
}
MARINE_SOURCES = {"TMDB": "TMDB_BUOY", "TMDP": "TMDP_BUOY", "PRES": "PMSL_BUOY", "U10": "U_BUOY", "V10": "V_BUOY"}
DRY_AIR_GAS_CONSTANT = 287.05
PROBE_FIELDS: dict[str, tuple[str, str]] = {
	"TCWV": ("kg m-2", "total column water vapor"),
	"PRECIP_RATE": ("mm h-1", "six-hour mean precipitation rate"),
}
FIELD_NAMES = (*FIELD_SOURCES, *PROBE_FIELDS)
FIELD_DIMS = ("member", "time", "latitude", "longitude")


def build_fields_dataset(
	decoded: Mapping[str, xr.Dataset],
	tcwv: xr.DataArray,
	precip: xr.DataArray,
	init_time: np.datetime64,
	model_name: str,
	bbox: BoundingBox = CONUS_BBOX,
	resolution_deg: float = 0.25,
	elevation_km: np.ndarray | None = None,
) -> xr.Dataset:
	"""Combine decoded products and probe outputs into one 17-variable dataset.

	Surface fields come from the marine decoder over water, because the surface decoder learned from land stations.

	Args:
		decoded: Decoded datasets for the products surface, marine, goes, and upper.
		tcwv: Total column water vapor from its probe.
		precip: Precipitation rate from its probe.
		init_time: Initialization time of the forecast.
		model_name: Name of the model.
		bbox: Bounding box of the grid.
		resolution_deg: Grid spacing in degrees.
		elevation_km: Optional surface height in km at each point. It converts sea-level pressure over lakes.

	Returns:
		A dataset with float32 variables on dims (member, time, latitude, longitude).
	"""
	ref = decoded["surface"]
	coords = {k: ref[k].values for k in FIELD_DIMS}
	lat2d, lon2d = np.meshgrid(coords["latitude"], coords["longitude"], indexing="ij")
	land = data.land_frac(lat2d, lon2d) >= 0.5
	height_m = np.zeros(land.shape) if elevation_km is None else elevation_km * 1000.0
	marine = decoded["marine"].transpose(*FIELD_DIMS)
	variables: dict[str, xr.DataArray] = {}
	for name, (product, source, units, long_name) in FIELD_SOURCES.items():
		values = decoded[product][source].transpose(*FIELD_DIMS).values.astype(np.float32)
		if name == "Z500":
			values = values / np.float32(GEOPOTENTIAL_G)
		if name == "SST":
			values = np.where(land, np.nan, values)
		if name in MARINE_SOURCES:
			over_water = marine[MARINE_SOURCES[name]].values
			if name == "PRES":
				scale_height = DRY_AIR_GAS_CONSTANT * marine["TMDB_BUOY"].values / GEOPOTENTIAL_G
				over_water = over_water * np.exp(-height_m / scale_height)
			values = np.where(land, values, over_water)
		variables[name] = xr.DataArray(
			values.astype(np.float32), dims=FIELD_DIMS, attrs={"units": units, "long_name": long_name}
		)
	for name, array in (("TCWV", tcwv), ("PRECIP_RATE", precip)):
		units, long_name = PROBE_FIELDS[name]
		values = array.transpose(*FIELD_DIMS).values.astype(np.float32)
		variables[name] = xr.DataArray(values, dims=FIELD_DIMS, attrs={"units": units, "long_name": long_name})
		variables[name].attrs["source"] = "BB-DOP linear probe trained on ERA5"
	variables["PRECIP_RATE"].attrs["averaging_hours"] = 6
	return xr.Dataset(
		variables,
		coords=coords,
		attrs={
			"init_time": str(np.datetime64(init_time, "s")),
			"model": model_name,
			"resolution_deg": float(resolution_deg),
			"bbox": f"{bbox.lat_min},{bbox.lat_max},{bbox.lon_min},{bbox.lon_max}",
		},
	)
