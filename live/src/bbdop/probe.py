"""Linear-probe training and regional xarray decoding for custom prediction variables."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import torch
import xarray as xr
from bbpop.forecast import Forecast
from bbpop.model.net import sample_points

from bbdop.regional import CONUS_BBOX, BoundingBox, build_regular_grid


@dataclasses.dataclass(frozen=True)
class LinearProbe:
	"""Trained linear probe mapping a latent state vector to a scalar physical variable.

	Attributes:
		weights: 1D float32 weight vector matching the model latent dimension.
		bias: Scalar intercept term in physical units.
		name: Variable name for xarray output.
		units: Physical unit string for xarray attributes.
		clip_min: Lower limit of the output, or None for no limit.
		transform: "identity", or "expm1" for a probe trained on log1p of a non-negative variable.
	"""

	weights: np.ndarray
	bias: float
	name: str
	units: str = "1"
	clip_min: float | None = None
	transform: str = "identity"

	def predict(self, features: np.ndarray) -> np.ndarray:
		"""Apply the linear probe to latent vectors along the last axis.

		Args:
			features: Array of shape (..., latent_dim).

		Returns:
			Float32 predictions of shape (...).

		Raises:
			ValueError: If the transform name is not known.
		"""
		raw = np.asarray(features, dtype=np.float32) @ self.weights + np.float32(self.bias)
		if self.transform == "expm1":
			raw = np.expm1(np.maximum(raw, 0.0))
		elif self.transform != "identity":
			raise ValueError(f"Unknown transform: {self.transform!r}")
		if self.clip_min is not None:
			raw = np.maximum(raw, np.float32(self.clip_min))
		return raw.astype(np.float32)


def save_probe(probe: LinearProbe, path: Path) -> None:
	"""Write a probe to an npz file.

	Args:
		probe: The probe to save.
		path: Destination file path.
	"""
	np.savez(
		path,
		weights=np.asarray(probe.weights, dtype=np.float32),
		bias=np.float32(probe.bias),
		name=probe.name,
		units=probe.units,
		clip_min=np.float32("nan") if probe.clip_min is None else np.float32(probe.clip_min),
		transform=probe.transform,
	)


def load_probe(path: Path) -> LinearProbe:
	"""Read a probe from an npz file written by save_probe.

	Args:
		path: Source file path.

	Returns:
		The loaded probe.
	"""
	with np.load(path, allow_pickle=False) as npz:
		clip = float(npz["clip_min"])
		return LinearProbe(
			weights=npz["weights"].astype(np.float32),
			bias=float(npz["bias"]),
			name=str(npz["name"]),
			units=str(npz["units"]),
			clip_min=None if np.isnan(clip) else clip,
			transform=str(npz["transform"]),
		)


def fit_linear_probe(
	features: np.ndarray,
	targets: np.ndarray,
	name: str,
	units: str = "1",
	ridge: float = 1.0,
) -> LinearProbe:
	"""Fit an L2-regularized linear probe from latent vectors to observed targets.

	Args:
		features: 2D array of shape (n_samples, latent_dim).
		targets: 1D array of shape (n_samples,) in target physical units.
		name: Output variable name.
		units: Physical unit label for metadata.
		ridge: L2 penalty strength applied to feature weights (intercept is unpenalized).

	Returns:
		A fitted LinearProbe instance.
	"""
	x_mat = np.asarray(features, dtype=np.float64)
	y_vec = np.asarray(targets, dtype=np.float64).ravel()
	n_samples, dim = x_mat.shape
	x_aug = np.column_stack([x_mat, np.ones(n_samples, dtype=np.float64)])
	penalty = ridge * np.eye(dim + 1, dtype=np.float64)
	penalty[-1, -1] = 0.0
	coef = np.linalg.solve(x_aug.T @ x_aug + penalty, x_aug.T @ y_vec)
	return LinearProbe(
		weights=coef[:-1].astype(np.float32),
		bias=float(coef[-1]),
		name=name,
		units=units,
	)


def sample_forecast_latents(
	fc: Forecast,
	lat: np.ndarray,
	lon: np.ndarray,
	valid_time: np.datetime64,
) -> np.ndarray:
	"""Interpolate forecast latent states bilinearly in space and linearly in time.

	Args:
		fc: Forecast instance holding CPU latent states.
		lat: 1D array of query latitudes in degrees.
		lon: 1D array of query longitudes in degrees.
		valid_time: Query timestamp within the forecast range.

	Returns:
		Float32 latent vectors of shape (members, n_points, head_dim).
	"""
	cfg = fc.model.net.cfg
	lat_arr = np.asarray(lat, dtype=np.float64).ravel()
	lon_arr = np.asarray(lon, dtype=np.float64).ravel()
	n_pts = lat_arr.size
	hours = float((np.asarray(valid_time, "datetime64[ns]") - fc.init_time) / np.timedelta64(1, "h"))
	step_pos = hours / cfg.frame_hours
	n_z = fc.latents.shape[1]
	k0_val = int(np.clip(np.floor(step_pos), 0, max(n_z - 2, 0)))
	k1_val = min(k0_val + 1, n_z - 1)
	weight = float(step_pos - k0_val)

	rows = torch.as_tensor((90.0 - lat_arr) / cfg.grid_spacing, dtype=torch.float32)
	cols = torch.as_tensor(np.mod(lon_arr, 360.0) / cfg.grid_spacing, dtype=torch.float32)
	idx0 = torch.full((n_pts,), k0_val, dtype=torch.long)
	idx1 = torch.full((n_pts,), k1_val, dtype=torch.long)

	out = np.empty((fc.members, n_pts, cfg.head_dim), dtype=np.float32)
	with torch.no_grad():
		for member_idx in range(fc.members):
			z_member = fc.latents[member_idx]
			z0 = sample_points(z_member, idx0, rows, cols).float()
			z1 = sample_points(z_member, idx1, rows, cols).float()
			blended = (1.0 - weight) * z0 + weight * z1
			out[member_idx] = blended.cpu().numpy()
	return out


def decode_probe_grid(
	fc: Forecast,
	probe: LinearProbe,
	bbox: BoundingBox = CONUS_BBOX,
	resolution_deg: float = 0.25,
	times: np.ndarray | None = None,
) -> xr.DataArray:
	"""Decode a custom LinearProbe variable across a regional grid into an xarray DataArray.

	Args:
		fc: Forecast instance holding CPU latent states.
		probe: Fitted LinearProbe for the new variable.
		bbox: Geographic bounding box to decode. Defaults to CONUS_BBOX.
		resolution_deg: Target grid spacing in degrees. Defaults to 0.25.
		times: Optional 1D array of valid times. Defaults to fc.valid_times.

	Returns:
		An xarray DataArray with dims (member, time, latitude, longitude).

	Raises:
		ValueError: If the probe transform is unknown.
	"""
	latitudes, longitudes = build_regular_grid(bbox, resolution_deg=resolution_deg)
	lat2d, lon2d = np.meshgrid(latitudes, longitudes, indexing="ij")
	device = fc.model.device
	cfg = fc.model.net.cfg
	rows = torch.as_tensor((90 - lat2d.ravel()) / cfg.grid_spacing, device=device)
	cols = torch.as_tensor((lon2d.ravel() % 360) / cfg.grid_spacing, device=device)
	batch = torch.zeros(rows.numel(), dtype=torch.long, device=device)
	valid_times = fc.valid_times if times is None else np.asarray(times, dtype="datetime64[ns]")
	hours = (valid_times - fc.init_time) / np.timedelta64(1, "h")
	steps = torch.as_tensor(hours / cfg.frame_hours, dtype=torch.float32, device=device)
	left = steps.floor().long().clamp(0, fc.latents.shape[1] - 2)
	weights = torch.as_tensor(probe.weights, dtype=torch.float32, device=device)

	# Linear projection commutes with interpolation. Sample one field instead of 512 channels.
	members = []
	for member in fc.latents:
		z = member.to(device=device, dtype=torch.float32)
		field = weights @ z.flatten(2) + probe.bias
		grid = field.reshape(1, len(member), *z.shape[-2:])
		sampled = sample_points(grid, batch, rows, cols).T
		raw = torch.lerp(sampled[left], sampled[left + 1], (steps - left)[:, None])
		if probe.transform == "expm1":
			raw = raw.clamp_min(0).expm1()
		elif probe.transform != "identity":
			raise ValueError(f"Unknown transform: {probe.transform!r}")
		if probe.clip_min is not None:
			raw = raw.clamp_min(probe.clip_min)
		members.append(raw.reshape(len(valid_times), *lat2d.shape).cpu().numpy())

	data = np.stack(members)
	return xr.DataArray(
		data=data,
		dims=("member", "time", "latitude", "longitude"),
		coords={
			"member": np.arange(fc.members),
			"time": valid_times,
			"latitude": latitudes,
			"longitude": longitudes,
		},
		name=probe.name,
		attrs={
			"units": probe.units,
			"model": fc.model.name,
			"init_time": str(np.datetime64(fc.init_time, "s")),
			"resolution_deg": float(resolution_deg),
		},
	)
