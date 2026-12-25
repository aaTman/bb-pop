"""Offline tests for the probe trainer. No test reads the network or a GPU."""

import datetime as dt
from pathlib import Path

import numpy as np
import pytest
import torch

from bbdop.probe import LinearProbe
from bbdop.train_probes import (
	Group,
	build_latent_script,
	cycle_times,
	era5_index,
	evaluate_probe,
	fit_best_probe,
	lat_mask,
	latent_features,
	mean_precip_rate,
	regression_metrics,
	solve_ridge,
	subsample_grid,
	training_cycle_times,
)


def test_sample_cycle_times_every_twelve_hours() -> None:
	"""The 2025 training run uses 12 cycles from 07-11T00 to 07-16T12."""
	cycles = training_cycle_times(smoke=True)
	assert len(cycles) == 12
	assert cycles[0] == dt.datetime(2025, 7, 11, 0, tzinfo=dt.UTC)
	assert cycles[-1] == dt.datetime(2025, 7, 16, 12, tzinfo=dt.UTC)
	assert cycle_times(cycles[0], cycles[1], 12) == cycles[:2]


def test_era5_index_counts_hours_since_1900() -> None:
	"""ARCO-ERA5 stores time as hours since 1900-01-01."""
	assert era5_index(dt.datetime(1900, 1, 2, 3, tzinfo=dt.UTC)) == 27
	assert era5_index(dt.datetime(2025, 7, 11, 0, tzinfo=dt.UTC)) == 1100328


def test_subsample_grid_takes_every_sixth_point() -> None:
	"""A 721 x 1440 field becomes 121 x 240."""
	field = np.arange(721 * 1440, dtype=np.float32).reshape(721, 1440)
	out = subsample_grid(field)
	assert out.shape == (121, 240)
	assert out[1, 2] == field[6, 12]


def test_mean_precip_rate_converts_metres_to_mm_per_hour() -> None:
	"""Six hourly accumulations in metres give one mean rate in mm per hour."""
	accum = np.zeros((6, 721, 1440), dtype=np.float32)
	accum[:, 0, 0] = np.array([0.001, 0.002, 0.0, 0.0, 0.0, 0.003])
	out = mean_precip_rate(accum)
	assert out.shape == (121, 240)
	assert out[0, 0] == pytest.approx(1.0)


def test_lat_mask_keeps_sixty_degrees() -> None:
	"""The mask is true for |lat| <= 60 on the 1.5 degree grid."""
	mask = lat_mask()
	assert mask.shape == (121, 240)
	assert mask[:, 0].sum() == 81
	assert not mask[0].any()
	assert mask[60].all()


def test_solve_ridge_recovers_weights() -> None:
	"""The normal equations return the known weights and bias."""
	rng = np.random.default_rng(1)
	x = rng.standard_normal((500, 6))
	w_true = np.array([1.0, -2.0, 0.5, 0.0, 3.0, -1.0])
	y = x @ w_true + 4.0
	x_aug = np.column_stack([x, np.ones(500)])
	weights, bias = solve_ridge(x_aug.T @ x_aug, x_aug.T @ y, 1e-6)
	np.testing.assert_allclose(weights, w_true, atol=1e-3)
	assert bias == pytest.approx(4.0, abs=1e-3)


def test_regression_metrics_perfect_and_biased() -> None:
	"""A perfect prediction has R2 and correlation 1. A shift keeps correlation 1 and gives RMSE."""
	truth = np.array([1.0, 2.0, 3.0, 4.0])
	perfect = regression_metrics(truth, truth)
	assert perfect["r2"] == pytest.approx(1.0)
	assert perfect["rmse"] == pytest.approx(0.0)
	shifted = regression_metrics(truth + 1.0, truth)
	assert shifted["corr"] == pytest.approx(1.0)
	assert shifted["rmse"] == pytest.approx(1.0)
	assert shifted["r2"] < 1.0


def make_groups(n_groups: int = 4, n: int = 200, dim: int = 5) -> list[Group]:
	"""Build groups of noisy linear data.

	Args:
		n_groups: Number of groups.
		n: Samples per group.
		dim: Feature count.

	Returns:
		Groups with one fold label each.
	"""
	rng = np.random.default_rng(3)
	w = rng.standard_normal(dim)
	groups = []
	for i in range(n_groups):
		x = rng.standard_normal((n, dim)).astype(np.float32)
		y = x @ w + 2.0 + 0.1 * rng.standard_normal(n)
		groups.append(Group(x=x, y=y, fold=i // 2))
	return groups


def test_fit_best_probe_selects_a_ridge_by_cross_validation() -> None:
	"""The fit returns a probe, the chosen ridge, and one score for each ridge."""
	groups = make_groups()
	probe, scores = fit_best_probe(groups, "TCWV", "kg m-2", ridges=(0.1, 10.0, 1e6), clip_min=None)
	assert isinstance(probe, LinearProbe)
	assert set(scores) == {0.1, 10.0, 1e6}
	assert min(scores, key=lambda r: scores[r]) in (0.1, 10.0)
	metrics = evaluate_probe(probe, groups[0].x, groups[0].y)
	assert metrics["r2"] > 0.99


def test_fit_best_probe_expm1_variant_predicts_physical_values() -> None:
	"""A probe trained on log1p of non-negative data predicts the physical values."""
	rng = np.random.default_rng(5)
	groups = []
	for i in range(4):
		x = rng.standard_normal((300, 4)).astype(np.float32)
		y = np.expm1(np.maximum(x[:, 0] * 0.5 + 1.0, 0.0))
		groups.append(Group(x=x, y=y, fold=i // 2))
	probe, _ = fit_best_probe(groups, "PRECIP_RATE", "mm h-1", ridges=(1e-3,), clip_min=0.0, transform="expm1")
	assert probe.transform == "expm1"
	preds = probe.predict(groups[0].x)
	assert preds.min() >= 0.0
	assert regression_metrics(preds, groups[0].y)["corr"] > 0.99


def test_latent_features_reshapes_to_cells_by_channel(tmp_path: Path) -> None:
	"""A saved forecast file gives one (cells, channels) matrix for each requested step."""
	latents = torch.arange(1 * 3 * 4 * 2 * 5, dtype=torch.float32).reshape(1, 3, 4, 2, 5)
	path = tmp_path / "fc.pt"
	torch.save({"latents": latents}, path)
	feats = latent_features(path, [0, 2])
	assert feats.shape == (2, 10, 4)
	assert feats[1, 3, 2] == latents[0, 2, 2, 0, 3]


def test_build_latent_script_runs_cycles_on_each_gpu() -> None:
	"""The container script starts one worker for each GPU and runs the cycles of that GPU in order."""
	inits = [f"2025-07-1{d}T{h:02d}" for d in (1, 2) for h in (0, 12)]
	script = build_latent_script(inits, "/data/obs/hist", "/data/latents", [0, 1], "bb-dop", 4)
	assert script.count("CUDA_VISIBLE_DEVICES=0") == 2
	assert script.count("CUDA_VISIBLE_DEVICES=1") == 2
	assert "--init 2025-07-11T00" in script
	assert "/data/obs/hist/20250711T00" in script
	assert "--out-file /data/latents/20250711T00.pt" in script
	assert 'wait "$pid"' in script


def test_training_worker_failure_reaches_caller(tmp_path: Path) -> None:
	"""A failed GPU worker must stop the fit even when another worker succeeds."""
	import subprocess

	script = build_latent_script(["2025-07-11T00", "2025-07-11T12"], "/obs", str(tmp_path), [0, 1], "bb-dop", 4)
	script = script.replace("/opt/bbdop/.venv/bin/bbdop-instance", "worker")
	# Use a shell function so extra command arguments do not change the test.
	result = subprocess.run(["bash", "-c", 'worker() { test "$CUDA_VISIBLE_DEVICES" = 1; }\n' + script], check=False)
	assert result.returncode == 1


def test_training_uses_staged_weights_and_skips_empty_slots() -> None:
	"""Use the local checkpoint even when only one GPU receives a cycle."""
	script = build_latent_script(["2025-07-11T00"], "/obs", "/out", [0, 1], "bb-dop", 4)
	assert "BBPOP_WEIGHTS=/data/weights" in script
	assert "() &" not in script


def test_same_target_stays_in_one_validation_fold(tmp_path: Path) -> None:
	"""Do not train on a target from another forecast in the validation set."""
	from bbdop.train_probes import build_groups, tag_of

	inits = training_cycle_times(smoke=True)[1:3]
	steps = (0, 2)
	shape = (121, 240)
	targets = {}
	for init in inits:
		torch.save({"latents": torch.zeros(1, 3, 1, *shape)}, tmp_path / f"{tag_of(init)}.pt")
		for step in steps:
			targets[f"{tag_of(init)}_{step}"] = (np.zeros(shape), np.zeros(shape))
	groups = build_groups(tmp_path, targets, inits, steps)
	for values in groups.values():
		assert values[1].fold == values[2].fold
		assert values[0].fold != values[1].fold


def test_validation_forecast_reaches_day_four() -> None:
	"""Check all 96 hours on the independent cycle while fitting only the first 24 hours in 2025."""
	script = build_latent_script(["2025-07-11T00", "2026-08-07T00"], "/obs", "/out", [0], "bb-dop", 4)
	assert "--init 2025-07-11T00 --steps 4" in script
	assert "--init 2026-08-07T00 --steps 16" in script


def test_fit_scores_late_forecasts_on_separate_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""Load each reference field once and score the day four forecast separately."""
	from bbdop import train_probes

	inits = training_cycle_times(smoke=True)[1:3]
	monkeypatch.setattr(train_probes, "training_cycle_times", lambda **kwargs: inits)
	monkeypatch.setattr(train_probes, "open_era5", lambda: None)
	reads: list[dt.datetime] = []
	truth = np.ones((121, 240), dtype=np.float32)
	truth[:, 120:] = 2

	def target(group: object, valid: dt.datetime) -> tuple[np.ndarray, np.ndarray]:
		reads.append(valid)
		return truth, truth

	monkeypatch.setattr(train_probes, "load_era5_targets", target)
	(tmp_path / "latents").mkdir()
	for init in [*inits, train_probes.HOLDOUT_INIT]:
		latent = torch.from_numpy(truth).expand(1, 17, 1, 121, 240)
		torch.save({"latents": latent}, tmp_path / "latents" / f"{train_probes.tag_of(init)}.pt")
	report = train_probes.run_fit(tmp_path, tmp_path / "probes", smoke=True)
	assert len(reads) == len(set(reads)) == 7 + 17
	assert "holdout_day_4" in report


def test_annual_cycles_cover_every_six_hour_target_once() -> None:
	"""Cover the 2025 calendar year and keep each 2026 test month separate."""
	from bbdop import train_probes as trainer

	cycles = trainer.training_cycle_times()
	times = [init + dt.timedelta(hours=hour) for init in cycles for hour in (0, 6, 12, 18)]
	start = dt.datetime(2025, 1, 1, tzinfo=dt.UTC)
	assert times == [start + dt.timedelta(hours=6 * step) for step in range(365 * 4)]
	assert [(t.year, t.month) for t in trainer.HOLDOUTS] == [(2026, month) for month in range(1, 10)]


def test_annual_latents_use_one_archive_and_full_test_forecasts() -> None:
	"""Use one archive across months. Keep long forecasts separate from the training cycles."""
	inits = ["2025-01-01T00", "2026-01-07T00", "2026-09-07T00"]
	script = build_latent_script(inits, "/archive", "/out", [0], "bb-dop", 3, dict.fromkeys(inits, "/archive"))
	assert script.count("--obs /archive ") == 3
	assert script.count("--steps 16 ") == 2
	assert script.count("--steps 3 ") == 1


def test_annual_cli_uses_separate_storage_and_no_live_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""Default to the annual archive and write candidates outside the live directory."""
	from bbdop import train_probes as trainer

	commands: list[list[str]] = []
	monkeypatch.setattr(trainer, "load_training_records", lambda *_: pytest.fail("sample data requested"))
	monkeypatch.setattr("bbdop.lambda_run.run_command", lambda cmd: commands.append(cmd) or "")
	assert trainer.main(["--work", str(tmp_path), "build-obs"]) == 0
	assert len(commands) == 1
	cmd = commands[0]
	assert "bbpop.copy" in cmd
	assert cmd[cmd.index("--start") + 1] == "2025-01-01T00"
	assert cmd[cmd.index("--end") + 1] == "2026-09-07T00"
	assert cmd[cmd.index("--out") + 1] == str(tmp_path / "obs")
	paths: list[tuple[Path, bool]] = []
	monkeypatch.setattr(trainer, "run_fit", lambda work, assets, *, smoke: paths.append((assets, smoke)) or {})
	for options in ([], ["--smoke"]):
		assert trainer.main([*options, "fit"]) == 0
	assert paths[0][0] != paths[1][0]
	assert all("instance" in path.parts for path, _ in paths)
	assert [smoke for _, smoke in paths] == [False, True]


def test_annual_gpu_staging_uses_a_separate_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""An annual run must never mix its files with the July sample."""
	from bbdop import train_probes as trainer

	commands: list[list[str]] = []
	monkeypatch.setattr(trainer, "load_training_records", lambda *_: pytest.fail("sample data requested"))
	monkeypatch.setattr("bbdop.lambda_run.run_command", lambda cmd: commands.append(cmd) or "")
	monkeypatch.setattr("bbdop.lambda_run.read_previous_profile", lambda *args: "bbdop")
	assert trainer.main(["--work", str(tmp_path), "latents", "--gpus", "0,1,2"]) == 0
	stage, worker, pull = commands
	assert "annual2025" in stage[-1]
	assert worker[-1].count("--obs /data/obs/annual2025 ") == 374
	assert worker[-1].count("--steps 16 ") == 9
	assert worker[-1].count("--steps 3 ") == 365
	assert len(worker[-1]) < 128 * 1024
	assert "annual2025" in pull[-1]


def test_annual_fit_requires_the_whole_archive_before_reading_era5(tmp_path: Path) -> None:
	"""Fail before any network request if even the final day is missing."""
	from bbdop import train_probes as trainer

	root = tmp_path / "latents"
	root.mkdir()
	for init in [*trainer.training_cycle_times()[:-1], *trainer.HOLDOUTS]:
		(root / f"{trainer.tag_of(init)}.pt").touch()
	with pytest.raises(FileNotFoundError, match="20251231T00"):
		trainer.run_fit(tmp_path, tmp_path / "probes", smoke=False)


def test_annual_fit_samples_all_months_and_scores_all_test_days(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""Exercise the full pipeline with a small stand-in for each archive."""
	from bbdop import train_probes as trainer

	inits = [dt.datetime(2025, month, 1, tzinfo=dt.UTC) for month in (1, 2)]
	monkeypatch.setattr(trainer, "training_cycle_times", lambda **kwargs: inits)
	monkeypatch.setattr(trainer, "HOLDOUTS", trainer.HOLDOUTS[:2])
	monkeypatch.setattr(trainer, "open_era5", lambda: None)
	field = np.arange(121 * 240, dtype=np.float32).reshape(121, 240) / 1000
	monkeypatch.setattr(trainer, "load_era5_targets", lambda *args, **kwargs: (field, field))
	(tmp_path / "latents").mkdir()
	for init in [*inits, *trainer.HOLDOUTS]:
		states = torch.from_numpy(field).expand(1, 17 if init.year == 2026 else 4, 1, 121, 240)
		torch.save({"latents": states}, tmp_path / "latents" / f"{trainer.tag_of(init)}.pt")
	out = tmp_path / "probes"
	monkeypatch.setattr(trainer, "ROOT", tmp_path)
	baseline = tmp_path / "assets" / "probes"
	baseline.mkdir(parents=True)
	for name in ("PRECIP_RATE", "TCWV"):
		trainer.save_probe(LinearProbe(np.array([0.5]), 0, name), baseline / f"{name.lower()}.npz")
	report = trainer.run_fit(tmp_path, out, smoke=False)
	assert report["train_pairs"] == {"TCWV": 8 * 2048, "PRECIP_RATE": 8 * 2048}
	assert report["training_times"] == 8
	assert report["holdout_cycles"] == ["20260107T00", "20260207T00"]
	day_four = report["holdout_day_4"]
	assert isinstance(day_four, dict)
	assert day_four["TCWV"]["n"] == 2 * 4 * field.size
	assert day_four["live_TCWV"]["n"] == day_four["TCWV"]["n"]
	assert day_four["live_PRECIP_RATE"]["rmse"] > day_four["PRECIP_RATE"]["rmse"]
	assert (out / "metrics.json").is_file()


def test_annual_precipitation_averages_over_the_whole_cell() -> None:
	"""A nearby storm belongs to the cell even when the centre stays dry."""
	from bbdop.train_probes import cell_mean_rain

	field = np.zeros((721, 1440), dtype=np.float32)
	field[360, -1] = 36
	field[360, 9] = 72
	rain = cell_mean_rain(field)
	assert rain.shape == (121, 240)
	assert rain[60, :3] == pytest.approx([1, 1, 1], abs=0.001)
	assert rain[60, -1] == 0
	np.testing.assert_allclose(cell_mean_rain(np.ones_like(field)), 1, atol=1e-5)


def test_build_targets_resumes_completed_months(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""Keep training and test data in separate stores and reuse finished months offline."""
	import xarray as xr

	from bbdop import train_probes as trainer

	start = dt.datetime(2025, 1, 1, tzinfo=dt.UTC)
	monkeypatch.setattr(trainer, "training_cycle_times", lambda **kwargs: [start])
	monkeypatch.setattr(trainer, "HOLDOUTS", trainer.HOLDOUTS[:1])
	monkeypatch.setattr(trainer, "open_era5", lambda: None)
	reads: list[dt.datetime] = []

	def read(group: object, valid: dt.datetime, *, area_average: bool) -> tuple[np.ndarray, np.ndarray]:
		assert area_average
		reads.append(valid)
		field = np.full((121, 240), valid.hour, dtype=np.float32)
		return field, field + 1

	monkeypatch.setattr(trainer, "load_era5_targets", read)
	assert trainer.main(["--work", str(tmp_path), "build-targets"]) == 0
	assert len(reads) == 4 + 17
	monkeypatch.setattr(trainer, "open_era5", lambda: pytest.fail("Cached data must work offline."))
	assert trainer.main(["--work", str(tmp_path), "build-targets"]) == 0
	ds = xr.open_zarr(tmp_path / "targets" / "2025-01.zarr", chunks=None)
	assert ds.TCWV.encoding["chunks"] == (1, 121, 240)
	assert ds.TCWV.shape == (4, 121, 240)
	assert ds.PRECIP_RATE.sel(time="2025-01-01T06:00", latitude=0, longitude=358.5).item() == 7
	assert (tmp_path / "targets" / "2026-01.zarr").is_dir()


def test_score_groups_reports_rain_extent_and_missed_heavier_rain() -> None:
	"""Show false light rain and missed 1 mm/h cells, even with a low overall error."""
	from bbdop.train_probes import score_groups

	truth = np.array([0, 0, 0.3, 1, 2], dtype=np.float32)
	pred = np.array([0.2, 0, 0.5, 0.6, 1.5], dtype=np.float32)
	group = Group(pred[:, None], truth, 1)
	probe = LinearProbe(np.array([1]), 0, "PRECIP_RATE")
	scores = score_groups({"trial": probe}, {"PRECIP_RATE": [group]})["trial"]
	assert scores["forecast_fraction_ge_0.1"] == pytest.approx(0.8)
	assert scores["observed_fraction_ge_0.1"] == pytest.approx(0.6)
	assert scores["hits_ge_1"] == 1
	assert scores["observed_ge_1"] == 2
	assert scores["forecast_ge_1"] == 1
