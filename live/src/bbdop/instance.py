"""Isolated server instance layout, environment setup, and asset provisioning."""

from __future__ import annotations

import dataclasses
import os
import shutil
from collections.abc import Callable, MutableMapping, Sequence
from pathlib import Path

from bbpop import checkpoint

KNOWN_MODELS: tuple[str, ...] = ("bb-dop", "bb-pop")


@dataclasses.dataclass(frozen=True)
class InstancePaths:
	"""Filesystem layout for an isolated BB-DOP and BB-POP server instance.

	Attributes:
		root: Base directory of the server instance.
		weights: Directory holding model checkpoint files.
		cache: Directory for general bbpop URL downloads.
		hf_home: Directory for Hugging Face Hub cache files.
		obs: Base directory for local observation Zarr stores.
		demo_obs: Directory holding demo observation Zarr stores.
		forecasts: Directory holding forecast output Zarr stores.
	"""

	root: Path
	weights: Path
	cache: Path
	hf_home: Path
	obs: Path
	demo_obs: Path
	forecasts: Path


def resolve_paths(root: Path) -> InstancePaths:
	"""Build the directory paths for an instance root without touching disk.

	Args:
		root: Base directory for the instance.

	Returns:
		An InstancePaths record for all instance subdirectories.
	"""
	return InstancePaths(
		root=root,
		weights=root / "weights",
		cache=root / "cache",
		hf_home=root / "hf_home",
		obs=root / "obs",
		demo_obs=root / "obs" / "demo",
		forecasts=root / "forecasts",
	)


def configure_instance(
	root: Path,
	environ: MutableMapping[str, str] | None = None,
) -> InstancePaths:
	"""Create instance directories and configure environment variables for isolation.

	Args:
		root: Base directory for the instance.
		environ: Target environment mapping. Defaults to os.environ.

	Returns:
		The created InstancePaths record.
	"""
	paths = resolve_paths(root)
	for directory in (
		paths.weights,
		paths.cache,
		paths.hf_home,
		paths.obs,
		paths.demo_obs,
		paths.forecasts,
	):
		directory.mkdir(parents=True, exist_ok=True)
	target_env = os.environ if environ is None else environ
	target_env["BBPOP_WEIGHTS"] = str(paths.weights)
	target_env["BBPOP_CACHE"] = str(paths.cache)
	target_env["HF_HOME"] = str(paths.hf_home)
	target_env["BBPOP_OBS"] = str(paths.demo_obs)
	return paths


def link_asset(source: Path, destination: Path) -> Path:
	"""Create a symlink at destination pointing to source, falling back to a copy.

	Args:
		source: Existing file or directory path.
		destination: Target link or copy path inside the instance.

	Returns:
		The destination path.
	"""
	resolved_source = source.resolve()
	if destination.is_symlink() or destination.exists():
		if destination.resolve() == resolved_source:
			return destination
		if destination.is_dir() and not destination.is_symlink():
			shutil.rmtree(destination)
		else:
			destination.unlink()
	try:
		destination.symlink_to(resolved_source)
	except OSError:
		if resolved_source.is_dir():
			shutil.copytree(resolved_source, destination)
		else:
			shutil.copy2(resolved_source, destination)
	return destination


def fetch_default_weight(model_name: str) -> Path:
	"""Download a released model checkpoint from the default Hugging Face repository.

	Args:
		model_name: Short model identifier such as bb-dop or bb-pop.

	Returns:
		Local cache path to the downloaded checkpoint file.
	"""
	hf_url = f"hf://{checkpoint.HF_REPO}@{checkpoint.HF_REVISION}/{checkpoint.MODELS[model_name]}"
	return checkpoint.fetch_hf(hf_url)


def provision_instance(
	root: Path,
	models: Sequence[str] = KNOWN_MODELS,
	include_demo: bool = True,
	weight_fetcher: Callable[[str], Path] | None = None,
	demo_fetcher: Callable[[], Path] | None = None,
	environ: MutableMapping[str, str] | None = None,
) -> dict[str, Path]:
	"""Download and link model checkpoints and demo observation stores into the instance.

	Args:
		root: Base directory for the instance.
		models: Sequence of model names to provision.
		include_demo: Whether to download and link the demo observation Zarr stores.
		weight_fetcher: Optional custom callable to fetch a model checkpoint by name.
		demo_fetcher: Optional custom callable to fetch the demo store directory.
		environ: Optional environment mapping to update. Defaults to os.environ.

	Returns:
		Mapping of provisioned asset names to their local paths inside the instance.
	"""
	paths = configure_instance(root, environ=environ)
	get_weight = fetch_default_weight if weight_fetcher is None else weight_fetcher
	get_demo = checkpoint.fetch_demo if demo_fetcher is None else demo_fetcher
	provisioned: dict[str, Path] = {}
	for name in models:
		src_weight = get_weight(name)
		dst_weight = paths.weights / f"{name}.pt"
		provisioned[name] = link_asset(src_weight, dst_weight)
	if include_demo:
		demo_dir = get_demo()
		for store in sorted(demo_dir.glob("*.zarr")):
			link_asset(store, paths.demo_obs / store.name)
		provisioned["demo_obs"] = paths.demo_obs
	return provisioned


def instance_status(root: Path) -> dict[str, object]:
	"""Report which checkpoints, demo observation stores, and forecast runs exist locally.

	Args:
		root: Base directory for the instance.

	Returns:
		Dictionary describing present weights, demo products, and forecast outputs.
	"""
	paths = resolve_paths(root)
	weights_present = {name: (paths.weights / f"{name}.pt").is_file() for name in KNOWN_MODELS}
	demo_products = (
		sorted(p.stem for p in paths.demo_obs.glob("*.zarr") if p.is_dir()) if paths.demo_obs.is_dir() else []
	)
	forecasts = sorted(p.name for p in paths.forecasts.iterdir() if p.is_dir()) if paths.forecasts.is_dir() else []
	return {
		"root": str(paths.root),
		"weights": weights_present,
		"demo_products": demo_products,
		"forecasts": forecasts,
	}
