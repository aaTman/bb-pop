"""Tests for multi-GPU ensemble sharding helpers."""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import torch
from bbpop import forecast
from bbpop.checkpoint import Model

from bbdop.cli import build_parser
from bbdop.multigpu import (
	build_shard_noise,
	build_worker_command,
	coordinator_device,
	launch_workers,
	parse_gpu_ids,
	partition_members,
	reassemble_latents,
	run_sharded_forecast,
	write_conus_fields,
)
from bbdop.probe import LinearProbe, save_probe
from tests.test_regional import make_field_inputs


def make_model(probabilistic: bool, e_dim: int = 3, p_dim: int = 2, extra: bool = True) -> Model:
	"""Build a small stand-in for a loaded model.

	Args:
		probabilistic: Whether the stand-in model has noise inputs.
		e_dim: Encoder noise size.
		p_dim: Processor noise size.
		extra: Value of the needs_extra_step flag.

	Returns:
		An object that has the attributes used by build_shard_noise.
	"""
	cfg = SimpleNamespace(e_noise_dim=e_dim, p_noise_dim=p_dim, needs_extra_step=extra)
	return cast(Model, SimpleNamespace(probabilistic=probabilistic, net=SimpleNamespace(cfg=cfg)))


def test_parse_gpu_ids_lists() -> None:
	"""Check that comma-separated indices become integers."""
	assert parse_gpu_ids("0,1, 2,3") == [0, 1, 2, 3]


@pytest.mark.parametrize("spec", ["cpu", "", "CPU"])
def test_parse_gpu_ids_cpu(spec: str) -> None:
	"""Check that cpu and empty specs give no GPUs.

	Args:
		spec: GPU specification text.
	"""
	assert parse_gpu_ids(spec) == []


@pytest.mark.parametrize("spec", ["0,a", "-1", "0,,1x"])
def test_parse_gpu_ids_invalid(spec: str) -> None:
	"""Check that bad items raise ValueError.

	Args:
		spec: GPU specification text.
	"""
	with pytest.raises(ValueError):
		parse_gpu_ids(spec)


def test_partition_members_even() -> None:
	"""Check that members split evenly and in order."""
	assert partition_members(8, [0, 1, 2, 3]) == [(0, [0, 1]), (1, [2, 3]), (2, [4, 5]), (3, [6, 7])]


def test_partition_members_uneven() -> None:
	"""Check that early shards take the extra members."""
	assert partition_members(10, [0, 1, 2, 3]) == [(0, [0, 1, 2]), (1, [3, 4, 5]), (2, [6, 7]), (3, [8, 9])]


def test_partition_members_fewer_members_than_gpus() -> None:
	"""Check that no shard is empty."""
	assert partition_members(2, [0, 1, 2, 3]) == [(0, [0]), (1, [1])]


def test_partition_members_no_gpus() -> None:
	"""Check that an empty GPU list gives no shards."""
	assert partition_members(4, []) == []


def test_build_shard_noise_deterministic_model() -> None:
	"""Check that a deterministic model gets no noise."""
	assert build_shard_noise(make_model(False), "2026-08-07T00", 2, [0], 0) is None


def test_build_shard_noise_matches_global_stream() -> None:
	"""Check that member 3 gets the same noise in any shard."""
	model = make_model(True)
	noise = build_shard_noise(model, "2026-08-07T00", 2, [2, 3], 7)
	assert noise is not None
	assert noise["e"].shape == (2, 3)
	assert noise["p"].shape == (2, 3, 2)
	e, p = forecast.member_noise(7, "2026-08-07T00", 3, 3, 2, 3)
	assert isinstance(noise["e"], np.ndarray)
	np.testing.assert_allclose(noise["e"][1], e.numpy())
	np.testing.assert_allclose(noise["p"][1], p.numpy())


def test_reassemble_latents_keeps_member_order() -> None:
	"""Check that shard tensors join in member order."""
	a = torch.zeros(2, 1, 1, 1, 1)
	b = torch.ones(1, 1, 1, 1, 1)
	out = reassemble_latents([(1, b), (0, a)])
	assert out.shape[0] == 3
	assert out[:, 0, 0, 0, 0].tolist() == [0.0, 0.0, 1.0]


def test_build_worker_command() -> None:
	"""Check the worker command line."""
	cmd = build_worker_command("bb-pop", "2026-08-07T00", 2, [4, 5], 1, 2, "cuda:0", "/data/obs", "/tmp/s0.pt")
	assert cmd[:4] == [sys.executable, "-m", "bbdop.cli", "shard-worker"]
	assert "4,5" in cmd
	assert "/tmp/s0.pt" in cmd


def test_launch_workers_staggers_and_waits() -> None:
	"""Check that workers start with a delay between them."""
	sleeps: list[float] = []
	ok = [sys.executable, "-c", "print('ok')"]
	launch_workers([(ok, {}), (ok, {})], 3.0, sleeps.append)
	assert sleeps == [3.0]


def test_launch_workers_failure_includes_stderr() -> None:
	"""Check that a failed worker raises RuntimeError with its stderr."""
	bad = [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]
	with pytest.raises(RuntimeError, match="boom"):
		launch_workers([(bad, {})], 0.0, lambda _: None)


def test_forecast_cli_defaults() -> None:
	"""Check the new forecast flag defaults."""
	args = build_parser().parse_args(["forecast"])
	assert (args.chunk, args.gpus, args.stagger) == (2, "0", 3.0)


def test_coordinator_device_uses_first_gpu() -> None:
	"""Check that multi-GPU decoding runs on the first assigned GPU, never CPU."""
	assert coordinator_device([(2, [0, 1]), (3, [2, 3])]) == "cuda:2"
	assert coordinator_device([(0, [0, 1]), (1, [2, 3])]) == "cuda:0"
	assert coordinator_device([(-1, [0, 1])]) == "cpu"
	assert coordinator_device([]) == "cpu"


def test_run_sharded_forecast_decodes_hourly_times(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
	"""Check that the decode interval gives hourly decode times to the regional decoder.

	Args:
		monkeypatch: Pytest fixture that patches module attributes.
		tmp_path: Temporary directory fixture.
	"""
	seen: dict[str, np.ndarray | None] = {}

	class FakeDataset:
		"""Stand-in for an xarray Dataset."""

		def to_zarr(self, path: str, mode: str) -> None:
			"""Do nothing.

			Args:
				path: Output path.
				mode: Zarr write mode.
			"""

	class FakeForecast:
		"""Stand-in for a forecast."""

		init_time = np.datetime64("2026-08-07T00", "ns")
		model = SimpleNamespace(name="bb-dop")

		def save(self, path: str) -> None:
			"""Do nothing.

			Args:
				path: Output path.
			"""

	def fake_decode(fc: FakeForecast, prod: str, **kwargs: np.ndarray | None | float | object) -> FakeDataset:
		"""Record the decode times.

		Args:
			fc: Fake forecast.
			prod: Product name.
			**kwargs: Decoder options.

		Returns:
			A fake dataset.
		"""
		seen["times"] = cast(np.ndarray | None, kwargs.get("times"))
		seen["elevation"] = cast(np.ndarray | None, kwargs.get("elevation_km"))
		return FakeDataset()

	monkeypatch.setattr("bbdop.multigpu.run_shard", lambda *a, **k: FakeForecast())
	monkeypatch.setattr("bbdop.multigpu.decode_regional_grid", fake_decode)
	monkeypatch.setattr("bbdop.multigpu.write_conus_fields", lambda *a, **k: tmp_path / "fields")
	run_sharded_forecast(
		"bb-dop", "obs", "2026-08-07T00", 16, 1, 0, 2, "cpu", 0.0, tmp_path, ["surface"], "conus", 0.25, 1
	)
	times = seen["times"]
	assert times is not None
	assert len(times) == 94
	assert seen["elevation"] is not None


def test_write_conus_fields_writes_one_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
	"""Check that write_conus_fields stores all 17 variables in fields_conus_0.25deg.zarr.

	Args:
		monkeypatch: Pytest fixture that patches module attributes.
		tmp_path: Temporary directory fixture.
	"""
	decoded, tcwv, precip = make_field_inputs()
	probes = tmp_path / "probes"
	probes.mkdir()
	for name in ("tcwv", "precip_rate"):
		save_probe(
			LinearProbe(weights=np.zeros(4, dtype=np.float32), bias=0.0, name=name.upper()), probes / f"{name}.npz"
		)
	groups: list[tuple[str, str | None]] = []

	def fake_decode(fc: object, prod: str, **kwargs: object) -> object:
		groups.append((prod, cast(str | None, kwargs.get("group"))))
		return decoded[prod]

	def fake_probe(fc: object, probe: LinearProbe, **kwargs: object) -> object:
		return tcwv if probe.name == "TCWV" else precip

	monkeypatch.setattr("bbdop.multigpu.decode_regional_grid", fake_decode)
	monkeypatch.setattr("bbdop.multigpu.decode_probe_grid", fake_probe)
	monkeypatch.setattr("bbdop.multigpu.terrain_height", lambda latitudes, longitudes: np.zeros((2, 2)))
	fc = SimpleNamespace(init_time=np.datetime64("2026-12-24T00", "ns"), model=SimpleNamespace(name="bb-dop"))
	times = np.datetime64("2026-12-24T03", "ns") + np.arange(3) * np.timedelta64(1, "h")
	out = write_conus_fields(cast(forecast.Forecast, fc), tmp_path, 0.25, times, probes)
	assert out == tmp_path / "fields_conus_0.25deg.zarr"
	import xarray as xr

	ds = xr.open_zarr(out)
	assert len(ds.data_vars) == 17
	assert ds["TCWV"].encoding["chunks"] == (1, 1, 2, 2)
	assert ("marine", "BUOY") in groups


@pytest.mark.parametrize(
	("region", "products", "write_fields", "expected"),
	[
		("conus", ["surface"], False, 1),
		("conus", ["upper"], False, 0),
		("conus", ["upper"], True, 1),
		("global", ["surface"], True, 0),
	],
)
def test_run_sharded_forecast_writes_fields_when_needed(
	monkeypatch: pytest.MonkeyPatch, tmp_path: Path, region: str, products: list[str], write_fields: bool, expected: int
) -> None:
	"""Check the rule that decides when the fields store is written.

	Args:
		monkeypatch: Pytest fixture that patches module attributes.
		tmp_path: Temporary directory fixture.
		region: Output region.
		products: Products to decode.
		write_fields: Value of the write_fields option.
		expected: Expected number of write_conus_fields calls.
	"""
	calls: list[int] = []

	class FakeDataset:
		"""Stand-in for an xarray Dataset."""

		def to_zarr(self, path: str, mode: str) -> None:
			"""Do nothing.

			Args:
				path: Output path.
				mode: Zarr write mode.
			"""

	class FakeForecast:
		"""Stand-in for a forecast."""

		init_time = np.datetime64("2026-08-07T00", "ns")
		model = SimpleNamespace(name="bb-dop")

		def save(self, path: str) -> None:
			"""Do nothing.

			Args:
				path: Output path.
			"""

		def to_zarr(self, out: str, products: list[str]) -> None:
			"""Do nothing.

			Args:
				out: Output path.
				products: Products.
			"""

	monkeypatch.setattr("bbdop.multigpu.run_shard", lambda *a, **k: FakeForecast())
	monkeypatch.setattr("bbdop.multigpu.decode_regional_grid", lambda *a, **k: FakeDataset())
	monkeypatch.setattr("bbdop.multigpu.write_conus_fields", lambda *a, **k: calls.append(1))
	run_sharded_forecast(
		"bb-dop", "obs", "2026-08-07T00", 16, 1, 0, 2, "cpu", 0.0, tmp_path, products, region, 0.25, 1, write_fields
	)
	assert len(calls) == expected


def test_ensemble_does_not_use_deterministic_probes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
	"""Keep the BB-DOP regression weights out of BB-POP ensemble products."""
	fc = SimpleNamespace(
		model=SimpleNamespace(name="bb-pop"), init_time=np.datetime64("2026-08-07T00", "ns"), save=lambda path: None
	)
	monkeypatch.setattr("bbdop.multigpu.run_shard", lambda *args: fc)
	monkeypatch.setattr(
		"bbdop.multigpu.decode_regional_grid", lambda *a, **k: SimpleNamespace(to_zarr=lambda *a, **k: None)
	)
	with pytest.raises(ValueError, match="BB-DOP"):
		run_sharded_forecast(
			"bb-pop",
			"obs",
			"2026-08-07T00",
			4,
			2,
			0,
			2,
			"cpu",
			0,
			tmp_path,
			["surface"],
			"conus",
			0.25,
			write_fields=True,
		)
	monkeypatch.setattr("bbdop.multigpu.write_conus_fields", lambda *args: pytest.fail("BB-DOP probe on BB-POP"))
	run_sharded_forecast("bb-pop", "obs", "2026-08-07T00", 4, 2, 0, 2, "cpu", 0, tmp_path, ["surface"], "conus", 0.25)
