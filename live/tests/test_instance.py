"""Tests for isolated server instance directory and environment management."""

from pathlib import Path

from bbdop.instance import configure_instance, instance_status, provision_instance, resolve_paths


def test_resolve_paths_layout(tmp_path: Path) -> None:
	"""Check that resolve_paths returns all expected subdirectories under the instance root.

	Args:
		tmp_path: Temporary directory fixture from pytest.
	"""
	paths = resolve_paths(tmp_path / "inst")
	assert paths.root == tmp_path / "inst"
	assert paths.weights == tmp_path / "inst" / "weights"
	assert paths.cache == tmp_path / "inst" / "cache"
	assert paths.hf_home == tmp_path / "inst" / "hf_home"
	assert paths.obs == tmp_path / "inst" / "obs"
	assert paths.demo_obs == tmp_path / "inst" / "obs" / "demo"
	assert paths.forecasts == tmp_path / "inst" / "forecasts"


def test_configure_instance_sets_environment(tmp_path: Path) -> None:
	"""Check that configure_instance creates directories and populates environment variables.

	Args:
		tmp_path: Temporary directory fixture from pytest.
	"""
	env: dict[str, str] = {}
	paths = configure_instance(tmp_path / "inst", environ=env)
	assert paths.weights.is_dir()
	assert paths.cache.is_dir()
	assert paths.hf_home.is_dir()
	assert paths.demo_obs.is_dir()
	assert paths.forecasts.is_dir()
	assert env["BBPOP_WEIGHTS"] == str(paths.weights)
	assert env["BBPOP_CACHE"] == str(paths.cache)
	assert env["HF_HOME"] == str(paths.hf_home)
	assert env["BBPOP_OBS"] == str(paths.demo_obs)


def test_provision_and_status(tmp_path: Path) -> None:
	"""Check that provision_instance populates local weights and demo stores and reports status.

	Args:
		tmp_path: Temporary directory fixture from pytest.
	"""
	source_dir = tmp_path / "remote"
	source_dir.mkdir()
	fake_dop = source_dir / "bb-dop.pt"
	fake_pop = source_dir / "bb-pop.pt"
	fake_dop.write_bytes(b"dop")
	fake_pop.write_bytes(b"pop")
	demo_src = source_dir / "demo"
	(demo_src / "surface.zarr").mkdir(parents=True)
	(demo_src / "upper.zarr").mkdir(parents=True)

	def fake_weight_fetcher(name: str) -> Path:
		return fake_dop if name == "bb-dop" else fake_pop

	def fake_demo_fetcher() -> Path:
		return demo_src

	inst_root = tmp_path / "server_instance"
	env: dict[str, str] = {}
	result = provision_instance(
		inst_root,
		models=("bb-dop", "bb-pop"),
		include_demo=True,
		weight_fetcher=fake_weight_fetcher,
		demo_fetcher=fake_demo_fetcher,
		environ=env,
	)
	assert result["bb-dop"].is_file()
	assert result["bb-pop"].is_file()
	assert (result["demo_obs"] / "surface.zarr").is_dir()

	status = instance_status(inst_root)
	assert status["weights"] == {"bb-dop": True, "bb-pop": True}
	assert status["demo_products"] == ["surface", "upper"]
