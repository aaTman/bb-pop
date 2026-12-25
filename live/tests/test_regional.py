"""Tests for regional high-resolution xarray decoding from latent trajectories."""

import numpy as np
import pytest
import torch
import xarray as xr
from bbpop.checkpoint import Model
from bbpop.data import Schema, Stats, statics_fields
from bbpop.forecast import Forecast
from bbpop.model.net import ModelConfig, Net

from bbdop.regional import (
	CONUS_BBOX,
	FIELD_NAMES,
	BoundingBox,
	build_decode_times,
	build_fields_dataset,
	build_regular_grid,
	decode_regional_grid,
	terrain_height,
)


def make_synthetic_forecast(members: int = 2, n_steps: int = 2) -> Forecast:
	"""Create a small in-memory Forecast object for fast CPU unit tests.

	Args:
		members: Number of ensemble members.
		n_steps: Number of 6-hour forecast steps.

	Returns:
		A synthetic Forecast instance with a surface product decoder.
	"""
	graph = {"dim": 16, "depth": 1, "num_heads": 2, "ffw_hidden": 16, "cap_deg": 15.0}
	cfg = ModelConfig(
		n_values=2,
		n_meta=4,
		n_statics=6,
		n_history=4,
		known_future=(True, True, True, True),
		mask_index=(0,),
		products=({"name": "surface", "values": [0, 1], "masks": [0], "meta": [0, 1, 2, 3]},),
		grid_shape=(13, 24),
		grid_spacing=15.0,
		encoder=graph,
		processor=graph,
		position=((0, 1, 2, 0.5, 0.3, 0.0, 0.3, 0.0, 0.3, -3.0),),
		groups={},
		head_dim=8,
		head_hidden=8,
		stem_dim=8,
		stem_hidden=8,
		stem_heads=2,
		stem_queries=1,
	)
	torch.manual_seed(0)
	net = Net(cfg).eval()
	schema = Schema.from_list(
		[
			{
				"name": "surface",
				"values": ["TMDB", "PRES"],
				"masked": [True, True],
				"meta": ["relative_time", "relative_latitude", "relative_longitude", "SELV"],
				"known_future": True,
			}
		]
	)
	stats = Stats(
		{
			"value_channels": ["surface/TMDB", "surface/PRES"],
			"value_mean": [285.0, 101325.0],
			"value_std": [10.0, 1000.0],
			"meta_channels": [
				"surface/relative_time",
				"surface/relative_latitude",
				"surface/relative_longitude",
				"surface/SELV",
			],
			"meta_mean": [0.5, 0.0, 0.0, 0.2],
			"meta_std": [0.3, 0.3, 0.3, 0.5],
		}
	)
	geo = {
		"land_sea_mask": np.zeros((13, 24), dtype=np.float32),
		"orography_km": np.zeros((13, 24), dtype=np.float32),
	}
	statics, names = statics_fields(geo, (13, 24))
	model = Model(
		net=net,
		name="BB-POP-TEST",
		info={"name": "BB-POP-TEST"},
		schema=schema,
		stats=stats,
		statics=statics,
		statics_names=names,
		inputs={},
		outputs={},
		device=torch.device("cpu"),
	)
	init_time = np.datetime64("2026-08-07T00", "ns")
	latents = torch.randn(members, n_steps + 1, cfg.head_dim, 13, 24)
	future_meta = torch.zeros(n_steps, cfg.n_meta, 13, 24, dtype=torch.float16)
	return Forecast(model, init_time, n_steps, latents, future_meta, "fp32", 0)


def test_build_regular_grid_conus_quarter_degree() -> None:
	"""Check that CONUS at 0.25 degrees yields exact 105x237 north-to-south coordinates."""
	lats, lons = build_regular_grid(CONUS_BBOX, resolution_deg=0.25)
	assert lats.shape == (105,)
	assert lons.shape == (237,)
	assert lats[0] == pytest.approx(50.0)
	assert lats[-1] == pytest.approx(24.0)
	assert lons[0] == pytest.approx(-125.0)
	assert lons[-1] == pytest.approx(-66.0)


def test_build_regular_grid_rejects_invalid_resolution() -> None:
	"""Check that non-positive grid spacing raises ValueError."""
	with pytest.raises(ValueError, match="resolution_deg"):
		build_regular_grid(CONUS_BBOX, resolution_deg=0.0)


def test_decode_regional_grid_returns_xarray_dataset() -> None:
	"""Check that decode_regional_grid produces a finite xarray Dataset on a custom region."""
	fc = make_synthetic_forecast(members=2, n_steps=2)
	bbox = BoundingBox(lat_min=35.0, lat_max=36.0, lon_min=-105.0, lon_max=-104.0)
	ds = decode_regional_grid(fc, "surface", bbox=bbox, resolution_deg=0.25)
	assert set(ds.data_vars) == {"TMDB", "PRES"}
	assert ds["TMDB"].dims == ("member", "time", "latitude", "longitude")
	assert ds["TMDB"].shape == (2, 2, 5, 5)
	assert ds["TMDB"].attrs["units"] == "K"
	assert np.isfinite(ds["TMDB"].values).all()


def test_decode_regional_grid_uses_station_elevation() -> None:
	"""The surface decoder reads the elevation that the caller gives for each grid point."""
	fc = make_synthetic_forecast(members=1)
	bbox = BoundingBox(lat_min=39.0, lat_max=40.0, lon_min=-106.0, lon_max=-105.0)
	low = decode_regional_grid(fc, "surface", bbox=bbox, resolution_deg=0.5, elevation_km=np.zeros((3, 3)))
	high = decode_regional_grid(fc, "surface", bbox=bbox, resolution_deg=0.5, elevation_km=np.full((3, 3), 3.0))
	assert not np.allclose(low["PRES"], high["PRES"])


def test_terrain_height_resolves_mountains() -> None:
	"""The terrain file separates the high Rockies from the plains and covers the CONUS grid."""
	latitudes, longitudes = build_regular_grid(CONUS_BBOX, 0.25)
	height = terrain_height(latitudes, longitudes)
	assert height.shape == (105, 237)
	assert np.isfinite(height).all()
	assert height.max() > 3.0
	plains = terrain_height(np.array([39.0]), np.array([-98.0]))[0, 0]
	assert 0.3 < plains < 0.6


def test_build_decode_times_six_hourly() -> None:
	"""Check the six hour interval gives one time per step."""
	init = np.datetime64("2026-08-07T00", "ns")
	times = build_decode_times(init, 3, 6)
	assert times.tolist() == (init + np.array([6, 12, 18]) * np.timedelta64(1, "h")).tolist()


def test_build_decode_times_hourly_96h() -> None:
	"""Check that hourly output for 16 steps runs from +3 h to +96 h."""
	init = np.datetime64("2026-08-07T00", "ns")
	times = build_decode_times(init, 16, 1)
	assert len(times) == 94
	assert times[0] == init + np.timedelta64(3, "h")
	assert times[-1] == init + np.timedelta64(96, "h")
	assert (np.diff(times) == np.timedelta64(1, "h")).all()


def test_build_decode_times_three_hourly() -> None:
	"""Check a three hour interval starts at +3 h."""
	init = np.datetime64("2026-08-07T00", "ns")
	times = build_decode_times(init, 2, 3)
	assert (times - init).astype("timedelta64[h]").astype(int).tolist() == [3, 6, 9, 12]


@pytest.mark.parametrize("interval", [0, -1, 13])
def test_build_decode_times_rejects_bad_interval(interval: int) -> None:
	"""Check that an interval below 1 or above the run length is refused.

	Args:
		interval: Interval in hours.
	"""
	with pytest.raises(ValueError, match="interval_hours"):
		build_decode_times(np.datetime64("2026-08-07T00", "ns"), 2, interval)


def make_field_inputs() -> tuple[dict[str, xr.Dataset], xr.DataArray, xr.DataArray]:
	"""Build small decoded datasets with the variables that the fields store needs.

	Returns:
		Decoded datasets by product, plus TCWV and PRECIP_RATE arrays, on a 2 x 2 grid and 3 times.
	"""
	lats = np.array([40.0, 30.0])
	lons = np.array([-100.0, -50.0])
	times = np.datetime64("2026-12-24T03", "ns") + np.arange(3) * np.timedelta64(1, "h")
	coords = {"member": [0], "time": times, "latitude": lats, "longitude": lons}
	dims = ("member", "time", "latitude", "longitude")

	def make(names: tuple[str, ...], offset: float) -> xr.Dataset:
		return xr.Dataset(
			{n: (dims, np.full((1, 3, 2, 2), offset + i, dtype=np.float32)) for i, n in enumerate(names)}, coords=coords
		)

	decoded = {
		"surface": make(("TMDB", "TMDP", "PRES", "U", "V"), 100.0),
		"marine": make(("PMSL_BUOY", "SST_BUOY", "TMDB_BUOY", "TMDP_BUOY", "U_BUOY", "V_BUOY"), 200.0),
		"goes": make(("TMBRST_allsky_00007", "TMBRST_allsky_00002"), 300.0),
		"upper": make(
			("TMDB_PRLC85000", "GP10_PRLC50000", "U_PRLC25000", "V_PRLC25000", "TMDP_PRLC85000", "TMDP_PRLC70000"),
			400.0,
		),
	}
	decoded["upper"]["GP10_PRLC50000"] = decoded["upper"]["GP10_PRLC50000"] * 0.0 + 9.80665 * 5500.0
	tcwv = xr.DataArray(np.full((1, 3, 2, 2), 25.0, dtype=np.float32), dims=dims, coords=coords, name="TCWV")
	precip = xr.DataArray(np.full((1, 3, 2, 2), 0.5, dtype=np.float32), dims=dims, coords=coords, name="PRECIP_RATE")
	return decoded, tcwv, precip


def test_build_fields_dataset_has_all_variables() -> None:
	"""Check names, units, dtype, attributes, and the geopotential conversion."""
	decoded, tcwv, precip = make_field_inputs()
	ds = build_fields_dataset(decoded, tcwv, precip, np.datetime64("2026-12-24T00", "ns"), "bb-dop")
	assert list(ds.data_vars) == list(FIELD_NAMES)
	assert len(ds.data_vars) == 17
	assert float(ds["TD850"].mean()) == 404.0
	assert float(ds["TD700"].mean()) == 405.0
	assert ds["PRECIP_RATE"].attrs["averaging_hours"] == 6
	for name in FIELD_NAMES:
		assert ds[name].dims == ("member", "time", "latitude", "longitude")
		assert ds[name].dtype == np.float32
		assert "units" in ds[name].attrs
		assert "long_name" in ds[name].attrs
	assert ds["Z500"].attrs["units"] == "m"
	assert float(ds["Z500"].isel(member=0, time=0, latitude=0, longitude=0)) == pytest.approx(5500.0, rel=1e-5)
	assert float(ds["U10"].isel(member=0, time=0, latitude=0, longitude=0)) == 103.0
	assert ds.attrs["init_time"] == "2026-12-24T00:00:00"
	assert ds.attrs["model"] == "bb-dop"
	assert ds.attrs["resolution_deg"] == 0.25
	assert ds.attrs["bbox"] == "24.0,50.0,-125.0,-66.0"


def test_build_fields_dataset_uses_marine_decoder_over_water() -> None:
	"""The surface decoder learned from land stations only, so water points use the marine decoder."""
	decoded, tcwv, precip = make_field_inputs()
	ds = build_fields_dataset(decoded, tcwv, precip, np.datetime64("2026-12-24T00", "ns"), "bb-dop")
	land = ds.sel(latitude=40.0, longitude=-100.0)
	water = ds.sel(latitude=30.0, longitude=-50.0)
	for name, over_land, over_water in (
		("TMDB", 100.0, 202.0),
		("TMDP", 101.0, 203.0),
		("PRES", 102.0, 200.0),
		("U10", 103.0, 204.0),
		("V10", 104.0, 205.0),
	):
		assert float(land[name].mean()) == over_land
		assert float(water[name].mean()) == over_water


def test_build_fields_dataset_reduces_lake_pressure_to_lake_height() -> None:
	"""A lake 180 m above the sea has a lower station pressure than its sea-level pressure."""
	decoded, tcwv, precip = make_field_inputs()
	init = np.datetime64("2026-12-24T00", "ns")
	ds = build_fields_dataset(decoded, tcwv, precip, init, "bb-dop", elevation_km=np.full((2, 2), 0.18))
	water = float(ds["PRES"].sel(latitude=30.0, longitude=-50.0).mean())
	assert water == pytest.approx(200.0 * np.exp(-9.80665 * 180.0 / (287.05 * 202.0)), rel=1e-4)


def test_build_fields_dataset_masks_sst_over_land() -> None:
	"""Check that SST is NaN on land cells and finite over the ocean."""
	decoded, tcwv, precip = make_field_inputs()
	ds = build_fields_dataset(decoded, tcwv, precip, np.datetime64("2026-12-24T00", "ns"), "bb-dop")
	sst = ds["SST"].isel(member=0, time=0)
	assert np.isnan(float(sst.sel(latitude=40.0, longitude=-100.0)))
	assert np.isfinite(float(sst.sel(latitude=30.0, longitude=-50.0)))
