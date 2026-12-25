"""Tests for ridge linear-probe fitting and xarray decoding on latent states."""

from pathlib import Path

import numpy as np
import pytest
import torch

from bbdop.probe import LinearProbe, decode_probe_grid, fit_linear_probe, load_probe, save_probe
from bbdop.regional import BoundingBox
from tests.test_regional import make_synthetic_forecast


def test_fit_linear_probe_recovers_linear_signal() -> None:
	"""Check that fit_linear_probe recovers a known linear combination of latent channels."""
	rng = np.random.default_rng(42)
	features = rng.standard_normal((200, 8)).astype(np.float32)
	true_weights = np.array([2.0, -1.5, 0.0, 0.5, 0.0, 0.0, 1.0, -0.5], dtype=np.float32)
	targets = features @ true_weights + 3.25
	probe = fit_linear_probe(features, targets, name="tcwv", units="kg m-2", ridge=1e-4)
	assert isinstance(probe, LinearProbe)
	preds = probe.predict(features)
	assert np.max(np.abs(preds - targets)) < 1e-2


def test_decode_probe_grid_shapes() -> None:
	"""Check that decode_probe_grid interpolates latents and returns an xarray DataArray."""
	fc = make_synthetic_forecast(members=2, n_steps=2)
	probe = LinearProbe(
		weights=np.ones(fc.model.net.cfg.head_dim, dtype=np.float32),
		bias=1.0,
		name="precip_rate",
		units="mm h-1",
	)
	bbox = BoundingBox(lat_min=30.0, lat_max=31.0, lon_min=-100.0, lon_max=-99.0)
	da = decode_probe_grid(fc, probe, bbox=bbox, resolution_deg=0.5)
	assert da.name == "precip_rate"
	assert da.dims == ("member", "time", "latitude", "longitude")
	assert da.shape == (2, 2, 3, 3)
	assert da.attrs["units"] == "mm h-1"
	assert torch.isfinite(torch.from_numpy(da.values)).all()
	assert da.values.mean() == pytest.approx(float(da.values.mean()))


def test_probe_clip_min_clamps_negative_output() -> None:
	"""Check that clip_min sets a floor on the predictions."""
	probe = LinearProbe(weights=np.array([1.0, 0.0], dtype=np.float32), bias=0.0, name="x", clip_min=0.0)
	preds = probe.predict(np.array([[-2.0, 5.0], [3.0, 5.0]], dtype=np.float32))
	assert preds.tolist() == [0.0, 3.0]


def test_probe_expm1_transform_inverts_log1p() -> None:
	"""Check that the expm1 transform maps a log1p value back to the physical value."""
	probe = LinearProbe(weights=np.array([1.0], dtype=np.float32), bias=0.0, name="p", transform="expm1", clip_min=0.0)
	preds = probe.predict(np.array([[np.log1p(2.0)], [-1.0]], dtype=np.float32))
	assert preds[0] == pytest.approx(2.0, rel=1e-5)
	assert preds[1] == 0.0


def test_save_and_load_probe_round_trip(tmp_path: Path) -> None:
	"""Check that save_probe and load_probe keep all 513 parameters and the metadata."""
	rng = np.random.default_rng(0)
	probe = LinearProbe(
		weights=rng.standard_normal(512).astype(np.float32),
		bias=1.5,
		name="TCWV",
		units="kg m-2",
		clip_min=0.0,
		transform="expm1",
	)
	path = tmp_path / "tcwv.npz"
	save_probe(probe, path)
	loaded = load_probe(path)
	assert loaded.weights.size + 1 == 513
	assert loaded.weights.dtype == np.float32
	np.testing.assert_array_equal(loaded.weights, probe.weights)
	assert loaded.bias == pytest.approx(1.5)
	assert (loaded.name, loaded.units, loaded.clip_min, loaded.transform) == ("TCWV", "kg m-2", 0.0, "expm1")


def test_save_and_load_probe_without_clip(tmp_path: Path) -> None:
	"""Check that a probe with no clip_min loads back with None."""
	probe = LinearProbe(weights=np.ones(4, dtype=np.float32), bias=0.0, name="a")
	save_probe(probe, tmp_path / "a.npz")
	assert load_probe(tmp_path / "a.npz").clip_min is None


@pytest.mark.parametrize("transform", ["identity", "expm1"])
def test_grid_projects_on_model_device_before_interpolation(monkeypatch: pytest.MonkeyPatch, transform: str) -> None:
	"""Match point predictions at fractional hours without calling the CPU predictor."""
	from bbdop.probe import sample_forecast_latents

	fc = make_synthetic_forecast()
	probe = LinearProbe(np.linspace(-0.5, 0.5, 8, dtype=np.float32), 0.1, "rain", "mm h-1", 0.0, transform)
	bbox = BoundingBox(lat_min=30, lat_max=31, lon_min=-1, lon_max=0)
	times = fc.init_time + np.array([3, 7, 12], dtype="timedelta64[h]")
	lat, lon = np.meshgrid([31, 30], [-1, 0], indexing="ij")
	expected = np.stack([probe.predict(sample_forecast_latents(fc, lat, lon, t)) for t in times], axis=1)
	monkeypatch.setattr(LinearProbe, "predict", lambda *_: pytest.fail("CPU predictor used for a forecast"))
	actual = decode_probe_grid(fc, probe, bbox, 1, times)
	np.testing.assert_allclose(actual.values.reshape(expected.shape), expected, atol=2e-6)
