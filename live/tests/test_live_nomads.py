"""Tests for live NOMADS download, BUFR extraction, and Zarr v3 gridding."""

from __future__ import annotations

import datetime as dt
import urllib.error
from pathlib import Path

import numpy as np
import pytest
import zarr

from bbdop.live_nomads import (
	DEMO_OBS_DIR,
	build_live_obs,
	concat_records,
	download_nomads_files,
	frame_times,
	grid_prepbufr_records,
	grid_satwnd_records,
	grid_swath_records,
	nomads_candidates,
	target_utc_hour,
	write_live_obs_stores,
)


def test_target_utc_hour_truncates_after_45_minute_delay() -> None:
	"""Target hour is now minus 45 minutes, truncated to the whole UTC hour."""
	now = dt.datetime(2026, 12, 24, 6, 30, tzinfo=dt.UTC)
	assert target_utc_hour(now) == dt.datetime(2026, 12, 24, 5, 0, tzinfo=dt.UTC)
	now_exact = dt.datetime(2026, 12, 24, 6, 45, tzinfo=dt.UTC)
	assert target_utc_hour(now_exact) == dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)


def test_target_utc_hour_waits_for_balloon_reports() -> None:
	"""The 00 and 12 UTC runs wait 75 minutes because the balloon file appears about 65 minutes after the hour."""
	early = dt.datetime(2026, 12, 25, 1, 0, tzinfo=dt.UTC)
	assert target_utc_hour(early) == dt.datetime(2026, 12, 24, 23, 0, tzinfo=dt.UTC)
	ready = dt.datetime(2026, 12, 25, 1, 15, tzinfo=dt.UTC)
	assert target_utc_hour(ready) == dt.datetime(2026, 12, 25, 0, 0, tzinfo=dt.UTC)


def test_frame_times_returns_four_six_hourly_steps() -> None:
	"""Frame times cover [T-18h, T-12h, T-6h, T] in UTC."""
	target = dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)
	times = frame_times(target)
	assert len(times) == 4
	assert times[0] == dt.datetime(2026, 12, 23, 12, 0, tzinfo=dt.UTC)
	assert times[-1] == target


def test_nomads_candidates_includes_gdas_gfs_and_rap() -> None:
	"""Candidate list covers 6-hourly global and hourly RAP files."""
	target = dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)
	items = nomads_candidates(target, now=dt.datetime(2026, 12, 24, 6, 50, tzinfo=dt.UTC))
	urls = {item.url for item in items}
	assert any("gdas.20261224/gdas.t00z.prepbufr.nr" in u for u in urls)
	assert any("gfs.20261224/gfs.t00z.1bamua.tm00.bufr_d" in u for u in urls)
	assert any("rap.20261224/rap.t06z.prepbufr.tm00.nr" in u for u in urls)
	assert any("rap.20261224/rap.t06z.satwnd.tm00.bufr_d" in u for u in urls)


def test_download_nomads_files_caches_and_skips_404(tmp_path: Path) -> None:
	"""Downloader caches existing files and skips 404 responses without error."""
	target = dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)
	items = nomads_candidates(target, now=dt.datetime(2026, 12, 24, 6, 50, tzinfo=dt.UTC))[:2]
	calls: list[str] = []

	def fake_fetch(url: str, dest: Path) -> None:
		calls.append(url)
		if url == items[0].url:
			dest.write_bytes(b"BUFR")
		else:
			raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

	downloaded = download_nomads_files(items, tmp_path, fetcher=fake_fetch)
	assert len(downloaded) == 1
	assert downloaded[0].path.read_bytes() == b"BUFR"
	assert len(calls) == 2

	# Second call reuses the cached file without fetching it again.
	calls.clear()
	downloaded_again = download_nomads_files(items[:1], tmp_path, fetcher=fake_fetch)
	assert len(downloaded_again) == 1
	assert calls == []


def test_grid_prepbufr_records_populates_surface_upper_aircraft_marine() -> None:
	"""Synthetic prepbufr records grid into surface, upper, aircraft, and marine arrays."""
	target = dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)
	t_epoch = target.timestamp()
	records = {
		"rec": np.array([0, 1, 2, 3], dtype=np.float64),
		"kind": np.array([0, 1, 2, 4], dtype=np.float64),
		"typ": np.array([181, 120, 133, 180], dtype=np.float64),
		"lat": np.array([40.5, 40.5, 40.5, 30.0], dtype=np.float64),
		"lon": np.array([260.0, 260.0, 260.0, 270.0], dtype=np.float64),
		"time": np.array([t_epoch, t_epoch, t_epoch, t_epoch], dtype=np.float64),
		"elv": np.array([500.0, 500.0, 1000.0, 0.0], dtype=np.float64),
		"pob": np.array([1013.25, 500.0, 250.0, 1010.0], dtype=np.float64),
		"zob": np.array([np.nan, 5500.0, np.nan, np.nan], dtype=np.float64),
		"tob": np.array([15.0, -15.0, -40.0, 22.0], dtype=np.float64),
		"tdo": np.array([10.0, -25.0, np.nan, 18.0], dtype=np.float64),
		"uob": np.array([3.0, 12.0, 25.0, -4.0], dtype=np.float64),
		"vob": np.array([-2.0, 5.0, 10.0, 2.0], dtype=np.float64),
		"pmo": np.array([np.nan, np.nan, np.nan, 1012.0], dtype=np.float64),
		"sst": np.array([np.nan, np.nan, np.nan, 297.15], dtype=np.float64),
	}
	gridded = grid_prepbufr_records(records, target)

	# Surface check at lat=40.5 -> row (90 - 40.5)/1.5 = 33, lon=260 -> col round(260/1.5)=173.
	surf = gridded["surface"]
	assert surf["coverage_mask"][3, 33, 173] == 1
	assert surf["PRES"][3, 33, 173] == pytest.approx(101325.0, rel=1e-4)
	assert surf["TMDB"][3, 33, 173] == pytest.approx(288.15, rel=1e-4)
	assert surf["SELV"][3, 33, 173] == pytest.approx(0.5, rel=1e-4)
	assert surf["n_obs"][3, 33, 173] == pytest.approx(1.0)

	# Upper check at 500 hPa (50000 Pa).
	upper = gridded["upper"]
	assert upper["coverage_mask"][3, 33, 173] == 1
	assert upper["GP10_PRLC50000"][3, 33, 173] == pytest.approx(5500.0 * 9.80665, rel=1e-4)
	assert upper["TMDB_PRLC50000"][3, 33, 173] == pytest.approx(258.15, rel=1e-4)

	# Aircraft check at 250 hPa layer.
	air = gridded["aircraft"]
	assert air["coverage_mask"][3, 33, 173] == 1
	assert air["TMDB_L250"][3, 33, 173] == pytest.approx(233.15, rel=1e-4)

	# Marine SHIP check at lat=30.0 -> row 40, lon=270.0 -> col 180.
	marine = gridded["marine"]
	assert marine["coverage_mask"][3, 40, 180] == 1
	assert marine["PMSL_SHIP"][3, 40, 180] == pytest.approx(101200.0, rel=1e-4)
	assert marine["SST_SHIP"][3, 40, 180] == pytest.approx(297.15, rel=1e-4)


def test_grid_swath_and_satwnd_records() -> None:
	"""Synthetic radiance and satwnd records grid into amsua, himawari, and amv."""
	target = dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)
	t_epoch = target.timestamp()

	amsu_head = np.array([[t_epoch, 0.0, 0.0, 3.0, 30.0, 45.0, 120.0, 90.0]], dtype=np.float64)
	amsu_tmb = np.full((1, 15), 250.0, dtype=np.float64)
	amsua = grid_swath_records({"head": amsu_head, "tmb": amsu_tmb}, target, product="amsua")
	assert amsua["coverage_mask"][3, 60, 0] == 1
	assert amsua["TMBR_00001"][3, 60, 0] == pytest.approx(250.0)
	assert amsua["is_metop_b"][3, 60, 0] == pytest.approx(1.0)
	assert amsua["sin_SAZA"][3, 60, 0] == pytest.approx(np.sin(np.radians(30.0)), rel=1e-4)

	ahi_head = np.array([[t_epoch, 0.0, 150.0, 174.0, 15.0, 30.0, np.nan, np.nan]], dtype=np.float64)
	ahi_tmb = np.full((1, 12), 275.0, dtype=np.float64)
	himawari = grid_swath_records({"head": ahi_head, "tmb": ahi_tmb}, target, product="himawari")
	assert himawari["coverage_mask"][3, 60, 100] == 1
	assert himawari["TMBRST_00001"][3, 60, 100] == pytest.approx(275.0)
	assert himawari["is_himawari_9"][3, 60, 100] == pytest.approx(1.0)

	satwnd = {
		"time": np.array([t_epoch], dtype=np.float64),
		"lat": np.array([0.0], dtype=np.float64),
		"lon": np.array([0.0], dtype=np.float64),
		"said": np.array([270.0], dtype=np.float64),
		"swcm": np.array([1.0], dtype=np.float64),
		"wdir": np.array([270.0], dtype=np.float64),
		"wspd": np.array([10.0], dtype=np.float64),
	}
	amv = grid_satwnd_records(satwnd, target)
	assert amv["coverage_mask"][3, 60, 0] == 1
	assert amv["U_IR"][3, 60, 0] == pytest.approx(10.0, abs=1e-4)
	assert amv["V_IR"][3, 60, 0] == pytest.approx(0.0, abs=1e-4)


def test_write_live_obs_stores_matches_demo_schema_and_loads_with_bbpop(tmp_path: Path) -> None:
	"""All 15 Zarr v3 stores match demo arrays and load via bbpop.data.read_frames."""
	if not DEMO_OBS_DIR.is_dir():
		pytest.skip("Demo observation stores are not present.")
	from bbpop.checkpoint import load
	from bbpop.data import ObservationSource, read_frames

	target = dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)
	t_epoch = target.timestamp()
	prep = {
		"rec": np.array([0.0]),
		"kind": np.array([0.0]),
		"typ": np.array([181.0]),
		"lat": np.array([40.5]),
		"lon": np.array([260.0]),
		"time": np.array([t_epoch]),
		"elv": np.array([500.0]),
		"pob": np.array([1013.25]),
		"zob": np.array([np.nan]),
		"tob": np.array([15.0]),
		"tdo": np.array([10.0]),
		"uob": np.array([3.0]),
		"vob": np.array([-2.0]),
		"pmo": np.array([np.nan]),
		"sst": np.array([np.nan]),
	}
	product_arrays = grid_prepbufr_records(prep, target)
	out_dir = tmp_path / "live_obs"
	write_live_obs_stores(out_dir, target, product_arrays, template_dir=DEMO_OBS_DIR)

	zarr_dirs = sorted(p.name for p in out_dir.glob("*.zarr"))
	assert len(zarr_dirs) == 15
	surf = zarr.open_group(str(out_dir / "surface.zarr"), mode="r")
	pres = surf["PRES"]
	has_data = surf["has_data"]
	lat_arr = surf["latitude"]
	lon_arr = surf["longitude"]
	assert isinstance(pres, zarr.Array)
	assert isinstance(has_data, zarr.Array)
	assert isinstance(lat_arr, zarr.Array)
	assert isinstance(lon_arr, zarr.Array)
	assert pres.shape == (4, 121, 240)
	assert has_data.shape == (4,)
	assert lat_arr.shape == (121,)
	assert lon_arr.shape == (240,)
	assert int(np.asarray(has_data)[3]) == 1

	ckpt = Path("instance/weights/bb-dop.pt")
	if ckpt.is_file():
		model = load(str(ckpt), device="cpu")
		times = np.array([np.datetime64(t.replace(tzinfo=None), "ns") for t in frame_times(target)])
		frames = read_frames(ObservationSource(str(out_dir)), model.schema, times, skip=("gnssro_per_level",))
		assert frames.values.shape[0] == 4
		assert frames.valid.sum() > 0


def test_build_live_obs_uses_injected_fetcher_and_extractor(tmp_path: Path) -> None:
	"""build_live_obs orchestrates download, extraction, and Zarr writing."""
	if not DEMO_OBS_DIR.is_dir():
		pytest.skip("Demo observation stores are not present.")
	target = dt.datetime(2026, 12, 24, 6, 0, tzinfo=dt.UTC)
	cache_dir = tmp_path / "cache"
	out_dir = tmp_path / "out_obs"

	def fake_fetch(url: str, dest: Path) -> None:
		if "gdas.20261224/gdas.t06z.prepbufr.nr" in url:
			dest.write_bytes(b"BUFR")
			return
		raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

	def fake_extract(kind: str, bufr_path: Path, out_npz: Path) -> None:
		assert kind == "prepbufr"
		np.savez_compressed(
			out_npz,
			rec=np.array([0.0]),
			kind=np.array([0.0]),
			typ=np.array([181.0]),
			lat=np.array([40.5]),
			lon=np.array([260.0]),
			time=np.array([target.timestamp()]),
			elv=np.array([500.0]),
			pob=np.array([1013.25]),
			zob=np.array([np.nan]),
			tob=np.array([15.0]),
			tdo=np.array([10.0]),
			uob=np.array([3.0]),
			vob=np.array([-2.0]),
			pmo=np.array([np.nan]),
			sst=np.array([np.nan]),
		)

	summary = build_live_obs(
		target=target,
		out_dir=out_dir,
		cache_dir=cache_dir,
		template_dir=DEMO_OBS_DIR,
		fetcher=fake_fetch,
		extractor=fake_extract,
	)
	assert summary["products"]["surface"]["valid_cells"] > 0


def test_missing_station_elevation_cannot_replace_kansas_pressure() -> None:
	"""Reject reports with missing elevation before they change any surface channel."""
	target = dt.datetime(2026, 12, 25, tzinfo=dt.UTC)
	records = {
		"kind": np.zeros(3),
		"pmo": np.full(3, np.nan),
		"sst": np.full(3, np.nan),
		"typ": np.full(3, 187.0),
		"time": np.full(3, target.timestamp()),
		"lat": np.array([39.38, 39.43, 39.43]),
		"lon": np.array([260.17, 258.95, 258.95]),
		"elv": np.array([678, 9999, np.nan]),
		"pob": np.array([933.7, 263.8, 263.8]),
		"tob": np.array([1.1, 3.6, 3.6]),
		"tdo": np.zeros(3),
		"uob": np.zeros(3),
		"vob": np.zeros(3),
	}
	cell = (3, 34, 173)
	surface = grid_prepbufr_records(records, target)["surface"]
	assert surface["PRES"][cell] == pytest.approx(93370)
	assert surface["SELV"][cell] == pytest.approx(0.678)
	assert surface["TMDB"][cell] == pytest.approx(274.25)
	assert surface["n_obs"][cell] == 1


TARGET = dt.datetime(2026, 12, 24, 12, tzinfo=dt.UTC)
SEA_CASES = ((244.5, 40.5), (280.0, 30.0))


def make_records(rows: list[dict[str, float]]) -> dict[str, np.ndarray]:
	"""Build prepbufr records at the target time. Each row overrides the defaults."""
	names = ("kind", "typ", "t29", "lat", "lon", "time", "launch_lat", "launch_lon", "launch_time", "elv")
	names += ("pob", "zob", "tob", "tdo", "uob", "vob", "pmo", "sst")
	default = {"kind": 0.0, "typ": 187.0, "lat": 40.5, "lon": 260.0, "time": TARGET.timestamp(), "elv": 500.0}
	full = [{**default, **row} for row in rows]
	for row in full:
		for axis in ("lat", "lon", "time"):
			row.setdefault(f"launch_{axis}", row[axis])
	return {name: np.array([row.get(name, np.nan) for row in full]) for name in names}


def test_surface_averages_stations_in_a_cell() -> None:
	"""A cell holds the mean of its stations, like the training data."""
	rows = [
		{"lat": 40.2, "elv": 400.0, "pob": 960.0, "tob": 4.0},
		{"lat": 40.6, "elv": 600.0, "pob": 940.0, "tob": 2.0},
	]
	surface = grid_prepbufr_records(make_records(rows), TARGET)["surface"]
	cell = (3, 33, 173)
	assert surface["PRES"][cell] == pytest.approx(95000.0)
	assert surface["SELV"][cell] == pytest.approx(0.5)
	assert surface["TMDB"][cell] == pytest.approx(276.15)
	assert surface["relative_latitude"][cell] == pytest.approx(-0.1 / 1.5, abs=1e-5)
	assert surface["n_obs"][cell] == 2


def test_surface_uses_report_nearest_window_centre_and_joins_wind() -> None:
	"""Each station gives one report. Its separate mass and wind records form that report."""
	now = TARGET.timestamp()
	rows = [
		{"time": now, "tob": 4.0},
		{"time": now + 3600, "tob": 9.0},
		{"time": now, "typ": 287.0, "uob": 5.0, "vob": 1.0},
	]
	surface = grid_prepbufr_records(make_records(rows), TARGET)["surface"]
	cell = (3, 33, 173)
	assert surface["TMDB"][cell] == pytest.approx(277.15)
	assert surface["U"][cell] == pytest.approx(5.0)
	assert surface["relative_time"][cell] == pytest.approx(0.5)
	assert surface["n_obs"][cell] == 1


def test_upper_keeps_one_launch_and_fills_missing_level_position() -> None:
	"""A cell holds one balloon. Levels without data keep the launch time, so their drift is zero."""
	launch = TARGET.timestamp() - 3600
	base = {"kind": 1.0, "typ": 120.0, "launch_time": launch, "time": launch + 1800, "launch_lat": 40.5}
	rows = [
		{**base, "pob": 500.0, "zob": 5500.0, "tob": -20.0},
		{**base, "pob": 850.0, "zob": 1400.0, "tob": 2.0},
		{**base, "launch_lat": 40.9, "pob": 500.0, "zob": 5900.0, "tob": -5.0},
	]
	upper = grid_prepbufr_records(make_records(rows), TARGET)["upper"]
	cell = (3, 33, 173)
	assert upper["GP10_PRLC50000"][cell] == pytest.approx(5500 * 9.80665)
	assert upper["relative_time"][cell] == pytest.approx(2 / 6)
	assert upper["relative_time_P50000"][cell] == pytest.approx(2.5 / 6)
	assert upper["relative_time_P25000"][cell] == pytest.approx(2 / 6)


def test_marine_separates_buoys_from_ships() -> None:
	"""Report type T29 separates moored buoys, drifting buoys, and ships."""
	rows = [
		{"kind": 4.0, "typ": 180.0, "t29": 563.0, "pob": 1010.0, "elv": 0.0},
		{"kind": 4.0, "typ": 180.0, "t29": 524.0, "pob": 1000.0, "elv": 0.0, "lat": 40.2},
		{"kind": 4.0, "typ": 180.0, "t29": 562.0, "pob": 990.0, "elv": 0.0, "lat": 30.0},
	]
	marine = grid_prepbufr_records(make_records(rows), TARGET)["marine"]
	assert marine["PMSL_BUOY"][3, 33, 173] == pytest.approx(101000.0)
	assert marine["PMSL_SHIP"][3, 33, 173] == pytest.approx(100000.0)
	assert marine["is_moored_BUOY"][3, 33, 173] == 1
	assert marine["is_bufr_BUOY"][3, 33, 173] == 1
	assert marine["is_bufr_SHIP"][3, 33, 173] == 1
	assert marine["is_moored_BUOY"][3, 40, 173] == 0
	assert marine["is_bufr_BUOY"][3, 40, 173] == 0


def test_marine_rejects_sea_temperature_below_freezing_point() -> None:
	"""Seawater freezes near 271.3 K. A colder value comes from a failed sensor."""
	rows = [{"kind": 4.0, "typ": 180.0, "t29": 564.0, "pob": 1010.0, "sst": sst, "lat": lat} for sst, lat in SEA_CASES]
	marine = grid_prepbufr_records(make_records(rows), TARGET)["marine"]
	assert marine["SST_BUOY_has_data"][3, 33, 173] == 0
	assert marine["SST_BUOY"][3, 40, 173] == pytest.approx(280.0)


def test_marine_skips_station_pressure_of_high_sites() -> None:
	"""A coastal site well above the sea without a sea-level pressure gives no sea-level pressure."""
	rows = [
		{"kind": 4.0, "typ": 180.0, "t29": 530.0, "pob": 975.0, "elv": 350.0},
		{"kind": 4.0, "typ": 180.0, "t29": 530.0, "pob": 1012.0, "elv": 3.0, "lat": 30.0},
	]
	marine = grid_prepbufr_records(make_records(rows), TARGET)["marine"]
	assert marine["PMSL_SHIP_has_data"][3, 33, 173] == 0
	assert marine["PMSL_SHIP"][3, 40, 173] == pytest.approx(101200.0)


def test_surface_elevation_matches_the_stations_with_pressure() -> None:
	"""A station without pressure must not change the elevation that goes with the mean pressure."""
	rows = [{"lat": 40.2, "elv": 400.0, "pob": 960.0}, {"lat": 40.6, "elv": 2000.0, "tob": 2.0}]
	surface = grid_prepbufr_records(make_records(rows), TARGET)["surface"]
	assert surface["SELV"][3, 33, 173] == pytest.approx(0.4)


def test_aircraft_averages_each_layer_and_skips_repeated_reports() -> None:
	"""The same report from two files counts once in the layer mean."""
	report = {"kind": 3.0, "typ": 130.0, "pob": 250.0, "tob": -50.0}
	rows = [report, report, {**report, "lat": 40.6, "tob": -44.0}]
	aircraft = grid_prepbufr_records(make_records(rows), TARGET)["aircraft"]
	assert aircraft["TMDB_L250"][3, 33, 173] == pytest.approx(226.15)
	assert aircraft["n_obs"][3, 33, 173] == 2


def test_swath_averages_the_satellite_with_most_reports() -> None:
	"""A cell holds the mean of one satellite. Reports from other satellites do not mix in."""
	now = TARGET.timestamp()
	head = np.array(
		[
			[now, 0.0, 0.0, 3, 10, 45, 120, 90],
			[now + 60, 0.3, 0.0, 3, 20, 45, 120, 90],
			[now + 60, 0.3, 0.0, 3, 20, 45, 120, 90],
			[now, 0.0, 0.0, 5, 50, 45, 120, 90],
		]
	)
	tmb = np.array([[200.0] * 5, [210.0, np.nan, 210, 210, 210], [210.0, np.nan, 210, 210, 210], [300.0] * 5])
	store = grid_swath_records({"head": head, "tmb": tmb}, TARGET, "mhs")
	cell = (3, 60, 0)
	assert store["n_obs"][cell] == 2
	assert store["is_metop_b"][cell] == 1
	assert store["is_metop_c"][cell] == 0
	assert store["TMBR_00001"][cell] == pytest.approx(205.0)
	assert store["TMBR_00002"][cell] == pytest.approx(200.0)
	assert store["sin_SAZA"][cell] == pytest.approx(np.sin(np.radians(15.0)), abs=1e-5)
	assert np.hypot(store["sin_SAZA"][cell], store["cos_SAZA"][cell]) == pytest.approx(1.0)


def test_atms_swath_has_22_channels_and_platform_flag() -> None:
	"""ATMS reports fill 22 channels and the NOAA-21 flag."""
	head = np.array([[TARGET.timestamp(), 0.0, 0.0, 226, 10, 45, 120, 90]])
	store = grid_swath_records({"head": head, "tmb": np.arange(200.0, 222.0)[None]}, TARGET, "atms")
	assert store["TMBR_00022"][3, 60, 0] == 221
	assert store["is_noaa_21"][3, 60, 0] == 1


def test_satwnd_averages_each_band() -> None:
	"""A band holds the mean of its winds."""
	rec = {key: np.zeros(2) for key in ("lat", "lon")}
	rec |= {"time": np.full(2, TARGET.timestamp()), "said": np.array([272.0, 273.0]), "swcm": np.ones(2)}
	rec |= {"wdir": np.full(2, 270.0), "wspd": np.array([10.0, 20.0])}
	amv = grid_satwnd_records(rec, TARGET)
	assert amv["U_IR"][3, 60, 0] == pytest.approx(15.0)
	assert amv["n_obs_IR"][3, 60, 0] == 2


def test_concat_records_fills_missing_keys() -> None:
	"""Records from several files join. A key that one file lacks becomes NaN."""
	joined = concat_records([{"a": np.array([1.0])}, {"a": np.array([2.0]), "b": np.array([3.0])}])
	assert joined["a"].tolist() == [1.0, 2.0]
	assert np.isnan(joined["b"][0])
	assert joined["b"][1] == 3.0
