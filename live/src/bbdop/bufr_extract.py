"""Standalone BUFR extractor. It runs in the pixi environment, not in the uv environment.

Usage: python bufr_extract.py KIND INPUT OUTPUT.npz

KIND is one of prepbufr, amsu, atms, ahi, or satwnd. The script writes flat arrays to an
NPZ file. It uses only numpy and ncepbufr so it needs nothing else.
"""

from __future__ import annotations

import calendar
import sys
from typing import Protocol

import numpy as np


class BufrHandle(Protocol):
	"""The part of a BUFR reader that the field readers use."""

	def read_subset(self, mnemonics: str, rep: bool = False, events: bool = False) -> np.ndarray:
		"""Read mnemonics from the loaded subset."""
		...


PREP_TYPES = {"ADPSFC": 0, "ADPUPA": 1, "AIRCAR": 2, "AIRCFT": 3, "SFCSHP": 4}
SWATH_HEADER = "YEAR MNTH DAYS HOUR MINU SECO SAID SAZA SOZA SOLAZI BEARAZ"
WIND_HEADER = "YEAR MNTH DAYS HOUR MINU SECO SAID SWCM WDIR WSPD"
SWATH_WIDTH = {"amsu": 15, "atms": 22, "ahi": 12}
VIRTUAL_TEMPERATURE_CODE = 8
QUALITY_MARKS = {  # Each mark and the values it covers. A failed pressure makes the whole level unusable.
	"pqm": ("pob", "zob", "tob", "tdo", "uob", "vob", "pmo"),
	"zqm": ("zob",),
	"tqm": ("tob",),
	"qqm": ("tdo",),
	"wqm": ("uob", "vob"),
}
FAILED_QUALITY_MARKS = (8, 10, 11, 12, 13, 14, 15)


class BufrReader:
	"""A BUFR file reader that skips the masked arrays of ncepbufr. This makes a read several times faster."""

	MAX_LEVELS = 5000
	MAX_EVENTS = 20

	def __init__(self, path: str) -> None:
		"""Open a BUFR file.

		Args:
			path: BUFR file path.
		"""
		import ncepbufr  # pyrefly: ignore [missing-import]

		self.library = ncepbufr._bufrlib
		self.file = ncepbufr.open(path)
		self.buffers: dict[tuple[int, bool], np.ndarray] = {}

	def read_subset(self, mnemonics: str, rep: bool = False, events: bool = False) -> np.ndarray:
		"""Read mnemonics from the loaded subset.

		Args:
			mnemonics: Space-separated mnemonics.
			rep: Read a repeated field.
			events: Read the event stack of each level.

		Returns:
			A float array with shape (mnemonics, levels) or (mnemonics, levels, events). Missing values are NaN.
		"""
		n = len(mnemonics.split())
		if (n, events) not in self.buffers:
			shape = (n, self.MAX_LEVELS, self.MAX_EVENTS) if events else (n, self.MAX_LEVELS)
			self.buffers[n, events] = np.empty(shape, dtype=np.float64, order="F")
		data = self.buffers[n, events]
		unit = self.file.lunit
		if events:
			levels = self.library.ufbevn(unit, data, mnemonics, n, self.MAX_LEVELS, self.MAX_EVENTS)
		elif rep:
			levels = self.library.ufbrep(unit, data, mnemonics, n, self.MAX_LEVELS)
		else:
			levels = self.library.ufbint(unit, data, mnemonics, n, self.MAX_LEVELS)
		out = data[:, :levels].copy()
		out[out >= 0.99 * self.file.missing_value] = np.nan
		return out


def satellite_channels(bufr: BufrHandle, mnemonic: str, width: int) -> np.ndarray:
	"""Read every channel of a radiance report.

	Args:
		bufr: Open ncepbufr handle with a loaded subset.
		mnemonic: Brightness temperature mnemonic.
		width: Number of channels to return.

	Returns:
		Brightness temperatures with NaN for missing channels.
	"""
	# Channels are a repeated field: a plain read gives only the first channel.
	found = bufr.read_subset(mnemonic, rep=True)[0]
	row = np.full(width, np.nan)
	row[: min(width, found.size)] = found[:width]
	return row


def report_position(bufr: BufrHandle) -> tuple[float, float]:
	"""Read the report position from its coarse or high-resolution fields.

	Args:
		bufr: Open ncepbufr handle with a loaded subset.

	Returns:
		Latitude and longitude in degrees.
	"""
	lat, lon, lat_high, lon_high = bufr.read_subset("CLAT CLON CLATH CLONH")[:, 0]
	return (float(lat_high), float(lon_high)) if np.isnan(lat) else (float(lat), float(lon))


def sensible_temperature(temperature: np.ndarray, codes: np.ndarray) -> np.ndarray:
	"""Take the sensible temperature from the event stack of each level.

	GDAS replaces most temperatures with virtual temperatures. The model trained on sensible temperatures.

	Args:
		temperature: Temperatures with shape (levels, events). The newest event is first.
		codes: Program codes with the same shape.

	Returns:
		One temperature per level. It is NaN if a level has only a virtual temperature.
	"""
	usable = np.isfinite(temperature) & (codes != VIRTUAL_TEMPERATURE_CODE)
	first = np.argmax(usable, axis=1)
	rows = np.arange(temperature.shape[0])
	return np.where(usable.any(axis=1), temperature[rows, first], np.nan)


def accepted_values(data: np.ndarray, marks: np.ndarray) -> np.ndarray:
	"""Replace values that failed NCEP quality control with NaN.

	Args:
		data: Observed values.
		marks: PREPBUFR quality marks.

	Returns:
		The values with NaN where the mark is a failure.
	"""
	return np.where(np.isin(marks, FAILED_QUALITY_MARKS), np.nan, data)


def epoch(year: float, month: float, day: float, hour: float, minute: float, second: float) -> float:
	"""Convert a UTC calendar time to epoch seconds.

	Args:
		year: Year.
		month: Month.
		day: Day of month.
		hour: Hour.
		minute: Minute.
		second: Second.

	Returns:
		Epoch seconds, or NaN when a field is missing.
	"""
	fields = (year, month, day, hour, minute, second)
	if any(np.isnan(f) for f in fields[:4]):
		return float("nan")
	minute = 0.0 if np.isnan(minute) else minute
	second = 0.0 if np.isnan(second) else second
	return calendar.timegm((int(year), int(month), int(day), int(hour), 0, 0)) + minute * 60.0 + second


def cycle_epoch(msg_date: int) -> float:
	"""Convert a BUFR message date (YYYYMMDDHH) to epoch seconds.

	Args:
		msg_date: Message date as an integer.

	Returns:
		Epoch seconds.
	"""
	text = str(msg_date)
	return float(calendar.timegm((int(text[:4]), int(text[4:6]), int(text[6:8]), int(text[8:10]), 0, 0)))


def extract_prepbufr(path: str) -> dict[str, np.ndarray]:
	"""Extract level records from a prepbufr file.

	Args:
		path: Prepbufr file path.

	Returns:
		Flat arrays with one row per level record.
	"""
	cols: dict[str, list[np.ndarray]] = {
		k: []
		for k in (
			"rec",
			"kind",
			"typ",
			"t29",
			"lat",
			"lon",
			"time",
			"launch_lat",
			"launch_lon",
			"launch_time",
			"elv",
			"pob",
			"zob",
			"tob",
			"tdo",
			"uob",
			"vob",
			"pmo",
			"sst",
			*QUALITY_MARKS,
		)
	}
	rec = 0
	bufr = BufrReader(path)
	while bufr.file.advance() == 0:
		kind = PREP_TYPES.get(bufr.file.msg_type)
		if kind is None:
			continue
		base = cycle_epoch(bufr.file.msg_date)
		while bufr.file.load_subset() == 0:
			head = bufr.read_subset("XOB YOB DHR TYP ELV T29")[:, 0]
			t0 = base + head[2] * 3600.0
			if np.isnan(t0):
				continue
			lev, marks, codes = np.split(bufr.read_subset("POB ZOB TOB TDO UOB VOB PQM ZQM TQM QQM WQM TPC"), [6, 11])
			n = lev.shape[1]
			if n == 0:
				continue
			lon = np.full(n, head[0])
			lat = np.full(n, head[1])
			time = np.full(n, t0)
			if kind == 1:
				drift = bufr.read_subset("XDR YDR HRDR")
				if drift.shape[1] == n:
					lon = np.where(np.isnan(drift[0]), lon, drift[0])
					lat = np.where(np.isnan(drift[1]), lat, drift[1])
					time = np.where(np.isnan(drift[2]), time, base + drift[2] * 3600.0)
			if (codes == VIRTUAL_TEMPERATURE_CODE).any():  # Event stacks are slow to read.
				stack = bufr.read_subset("TOB TPC", events=True)
				lev[2] = sensible_temperature(stack[0], stack[1])
			nan = np.full(n, np.nan)
			pmo, sst = nan, nan
			if kind == 4:
				pmo = np.full(n, bufr.read_subset("PMO")[0, 0])
				sst = np.full(n, bufr.read_subset("SST1")[0, 0])
			for key, arr in (
				("rec", np.full(n, rec)),
				("kind", np.full(n, kind)),
				("typ", np.full(n, head[3])),
				("t29", np.full(n, head[5])),
				("lat", lat),
				("lon", lon),
				("time", time),
				("launch_lat", np.full(n, head[1])),
				("launch_lon", np.full(n, head[0])),
				("launch_time", np.full(n, t0)),
				("elv", np.full(n, head[4])),
				("pob", lev[0]),
				("zob", lev[1]),
				("tob", lev[2]),
				("tdo", lev[3]),
				("uob", lev[4]),
				("vob", lev[5]),
				("pmo", pmo),
				("sst", sst),
				*zip(QUALITY_MARKS, marks, strict=True),
			):
				cols[key].append(np.asarray(arr, dtype=np.float64))
			rec += 1
	bufr.file.close()
	out = {k: np.concatenate(v) if v else np.zeros(0) for k, v in cols.items()}
	marks_by_name = {name: out.pop(name) for name in QUALITY_MARKS}
	for mark, names in QUALITY_MARKS.items():
		for name in names:
			out[name] = accepted_values(out[name], marks_by_name[mark])
	return out


def extract_swath(path: str, kind: str) -> dict[str, np.ndarray]:
	"""Extract brightness temperature reports from a radiance file.

	Args:
		path: BUFR file path.
		kind: One of amsu, atms, or ahi.

	Returns:
		Flat arrays with one row per report. The tmb array has one column per channel.
	"""
	channel = "TMBRST" if kind == "ahi" else "TMBR"
	width = SWATH_WIDTH[kind]
	head_rows: list[np.ndarray] = []
	tmb_rows: list[np.ndarray] = []
	bufr = BufrReader(path)
	while bufr.file.advance() == 0:
		while bufr.file.load_subset() == 0:
			head = bufr.read_subset(SWATH_HEADER)[:, 0]
			t0 = epoch(*head[:6])
			if np.isnan(t0):
				continue
			row = satellite_channels(bufr, channel, width)
			if np.isnan(row).all():
				continue
			head_rows.append(np.array([t0, *report_position(bufr), *head[6:]]))
			tmb_rows.append(row)
	bufr.file.close()
	if not head_rows:
		return {"head": np.zeros((0, 8)), "tmb": np.zeros((0, width))}
	return {"head": np.stack(head_rows), "tmb": np.stack(tmb_rows)}


def extract_satwnd(path: str) -> dict[str, np.ndarray]:
	"""Extract atmospheric motion vectors from a satwnd file.

	Args:
		path: BUFR file path.

	Returns:
		Flat arrays: time, lat, lon, said, swcm, wdir, wspd.
	"""
	rows: list[np.ndarray] = []
	bufr = BufrReader(path)
	while bufr.file.advance() == 0:
		while bufr.file.load_subset() == 0:
			head = bufr.read_subset(WIND_HEADER)[:, 0]
			t0 = epoch(*head[:6])
			if np.isnan(t0) or np.isnan(head[8:10]).any():
				continue
			rows.append(np.array([t0, *report_position(bufr), *head[6:]]))
	bufr.file.close()
	table = np.stack(rows) if rows else np.zeros((0, 7))
	return dict(zip(("time", "lat", "lon", "said", "swcm", "wdir", "wspd"), table.T, strict=True))


def main(argv: list[str]) -> int:
	"""Run the extractor.

	Args:
		argv: Arguments: kind, input path, output path.

	Returns:
		Process exit code.
	"""
	kind, path, out = argv
	if kind == "prepbufr":
		data = extract_prepbufr(path)
	elif kind in SWATH_WIDTH:
		data = extract_swath(path, kind)
	elif kind == "satwnd":
		data = extract_satwnd(path)
	else:
		raise SystemExit(f"unknown kind {kind}")
	np.savez_compressed(out, **data)  # pyrefly: ignore [bad-argument-type]
	return 0


if __name__ == "__main__":
	raise SystemExit(main(sys.argv[1:]))
