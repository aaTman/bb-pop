"""Tests for the NNJA-AI Parquet readers. All tests use small in-memory tables."""

import datetime as dt

import numpy as np
import pyarrow as pa
import pytest

from bbdop.nnja import (
	align_levels,
	first_of_list,
	prepbufr_columns,
	prepbufr_records,
	swath_records,
)

EPOCH = 1752192000
MSG = dt.datetime(2025, 7, 11, 0, 0, tzinfo=dt.UTC)


def test_first_of_list_handles_empty_and_null_lists() -> None:
	"""The first element is returned. Empty and null lists give NaN."""
	arr = pa.array([[1.0, 2.0], [], None, [3.0]], type=pa.list_(pa.float64()))
	out = first_of_list(arr)
	assert out[0] == 1.0
	assert np.isnan(out[1])
	assert np.isnan(out[2])
	assert out[3] == 3.0


def test_align_levels_pads_short_columns() -> None:
	"""A column with fewer levels than the reference gets NaN for the missing levels."""
	ref = np.array([0, 2, 3])
	values = np.array([10.0, 20.0])
	offsets = np.array([0, 1, 2])
	out = align_levels(values, offsets, ref)
	assert out[0] == 10.0
	assert np.isnan(out[1])
	assert out[2] == 20.0


def make_surface_table() -> pa.Table:
	"""Build a two-row ADPSFC-like table.

	Returns:
		An Arrow table with nested event columns.
	"""
	return pa.table(
		{
			"MSG_DATE": pa.array([MSG, MSG], type=pa.timestamp("ms", tz="UTC")),
			"LAT": pa.array([40.0, 41.0], type=pa.float32()),
			"LON": pa.array([-100.0, -101.0], type=pa.float32()),
			"ELV": pa.array([500, 600], type=pa.int32()),
			"TYP": pa.array([181, 281], type=pa.int32()),
			"OBS_TIME_EPOCH": pa.array([EPOCH, EPOCH + 60], type=pa.int64()),
			"P___INFO": pa.array([{"P__EVENT": {"POB": [950.0, 940.0]}}, {"P__EVENT": {"POB": []}}]),
			"Q___INFO": pa.array([{"TDO": 2.0}, {"TDO": None}]),
			"T___INFO": pa.array([{"T__EVENT": {"TOB": [5.0]}}, {"T__EVENT": {"TOB": [6.0]}}]),
			"Z___INFO": pa.array([{"Z__EVENT": {"ZOB": [500]}}, {"Z__EVENT": {"ZOB": [600]}}]),
			"W___INFO": pa.array([{"W__EVENT": {"UOB": [1.5], "VOB": [-2.0]}}, {"W__EVENT": {"UOB": [], "VOB": []}}]),
		}
	)


def test_prepbufr_records_single_level() -> None:
	"""Surface reports keep the first event of each list."""
	rec = prepbufr_records(make_surface_table(), "ADPSFC")
	assert rec["kind"].tolist() == [0.0, 0.0]
	assert rec["pob"][0] == 950.0
	assert np.isnan(rec["pob"][1])
	assert rec["tdo"][0] == 2.0
	assert rec["tob"].tolist() == [5.0, 6.0]
	assert rec["uob"][0] == 1.5
	assert rec["time"].tolist() == [EPOCH, EPOCH + 60]
	assert rec["lat"].tolist() == [40.0, 41.0]


def test_prepbufr_records_multi_level_uses_drift() -> None:
	"""Upper-air levels become one record each. Drift time and position replace the launch values."""
	rows = pa.array(
		[
			{
				"P___INFO": {"P__EVENT": {"POB": [[1000.0], [990.0]]}},
				"Z___INFO": {"Z__EVENT": {"ZOB": [[100], [110]]}},
				"T___INFO": {"T__EVENT": {"TOB": [[20.0], [19.0]]}},
				"Q___INFO": {"TDO": [15.0, 14.0]},
				"W___INFO": {"W__EVENT": {"UOB": [[1.0], [2.0]], "VOB": [[4.0], [5.0]]}},
				"DRFTINFO": {"XDR": [-100.5, None], "YDR": [40.5, None], "HRDR": [0.25, None]},
			},
			{
				"P___INFO": {"P__EVENT": {"POB": [[850.0]]}},
				"Z___INFO": {"Z__EVENT": {"ZOB": [[1500]]}},
				"T___INFO": {"T__EVENT": {"TOB": [[10.0]]}},
				"Q___INFO": {"TDO": [5.0]},
				"W___INFO": {"W__EVENT": {"UOB": [[3.0]], "VOB": [[6.0]]}},
				"DRFTINFO": {"XDR": [None], "YDR": [None], "HRDR": [None]},
			},
		]
	)
	table = pa.table(
		{
			"MSG_DATE": pa.array([MSG, MSG], type=pa.timestamp("ms", tz="UTC")),
			"LAT": pa.array([40.0, 41.0], type=pa.float32()),
			"LON": pa.array([-100.0, -101.0], type=pa.float32()),
			"ELV": pa.array([500, 600], type=pa.int32()),
			"TYP": pa.array([120, 120], type=pa.int32()),
			"OBS_TIME_EPOCH": pa.array([EPOCH, EPOCH], type=pa.int64()),
			"PRSLEVEL": rows,
		}
	)
	rec = prepbufr_records(table, "ADPUPA")
	assert rec["kind"].tolist() == [1.0, 1.0, 1.0]
	assert rec["pob"].tolist() == [1000.0, 990.0, 850.0]
	assert rec["lon"].tolist() == [-100.5, -100.0, -101.0]
	assert rec["time"][0] == pytest.approx(EPOCH + 900.0)
	assert rec["time"][1] == EPOCH
	assert rec["elv"].tolist() == [500.0, 500.0, 600.0]


def test_swath_records_amsua() -> None:
	"""AMSU-A reports give a head matrix and one brightness temperature column per channel."""
	tmbr = [[250.0 + c for c in range(15)], [None] * 14 + [260.0]]
	table = pa.table(
		{
			"OBS_TIME_EPOCH": pa.array([EPOCH, EPOCH + 8], type=pa.int64()),
			"LAT": pa.array([10.0, 11.0], type=pa.float32()),
			"LON": pa.array([20.0, 21.0], type=pa.float32()),
			"SAID": pa.array([3, 4], type=pa.int32()),
			"SAZA": pa.array([1.0, 2.0]),
			"SOZA": pa.array([3.0, 4.0]),
			"SOLAZI": pa.array([5.0, 6.0]),
			"BEARAZ": pa.array([7.0, 8.0]),
			"BRITCSTC": pa.array(
				[{"TMBR": r} for r in tmbr],
				type=pa.struct([("TMBR", pa.list_(pa.float64(), 15))]),
			),
		}
	)
	out = swath_records(table, "amsua")
	assert out["head"].shape == (2, 8)
	assert out["head"][0].tolist() == [EPOCH, pytest.approx(10.0), pytest.approx(20.0), 3.0, 1.0, 3.0, 5.0, 7.0]
	assert out["tmb"].shape == (2, 15)
	assert out["tmb"][0, 2] == 252.0
	assert np.isnan(out["tmb"][1, 0])


def test_swath_records_himawari() -> None:
	"""Himawari reports read SAID, angles, and the 12-element brightness temperature list."""
	table = pa.table(
		{
			"OBS_TIME_EPOCH": pa.array([EPOCH], type=pa.int64()),
			"LAT": pa.array([10.0], type=pa.float32()),
			"LON": pa.array([140.0], type=pa.float32()),
			"SAZA": pa.array([30.0]),
			"SOZA": pa.array([40.0]),
			"SIDGRSEQ": pa.array([{"SAID": 173}]),
			"RPSEQ11": pa.array([{"TMBRST": [280.0] * 12}], type=pa.struct([("TMBRST", pa.list_(pa.float64(), 12))])),
		}
	)
	out = swath_records(table, "himawari")
	assert out["head"][0, 3] == 173.0
	assert out["head"][0, 4:6].tolist() == [30.0, 40.0]
	assert out["tmb"].shape == (1, 12)


def test_prepbufr_columns_use_level_group() -> None:
	"""Upper-air and aircraft subsets read the level group. Surface subsets do not."""
	assert any(c.startswith("PRSLEVEL.") for c in prepbufr_columns("ADPUPA"))
	assert any(c.startswith("PRSLEVLA.") for c in prepbufr_columns("AIRCFT"))
	assert "PMSL_SEQ.PMO" in prepbufr_columns("SFCSHP")
	assert not any(c.startswith("PRSLEV") for c in prepbufr_columns("ADPSFC"))


def test_prepbufr_records_accept_flat_dotted_columns() -> None:
	"""Tables read with nested column selection hold flat columns named by their dotted path."""
	table = make_surface_table()
	flat = pa.table(
		{
			**{n: table[n] for n in ("MSG_DATE", "LAT", "LON", "ELV", "TYP", "OBS_TIME_EPOCH")},
			"P___INFO.P__EVENT.POB": pa.array([[950.0], []]),
			"Q___INFO.TDO": pa.array([2.0, None]),
			"T___INFO.T__EVENT.TOB": pa.array([[5.0], [6.0]]),
			"Z___INFO.Z__EVENT.ZOB": pa.array([[500], [600]]),
			"W___INFO.W__EVENT.UOB": pa.array([[1.5], []]),
			"W___INFO.W__EVENT.VOB": pa.array([[-2.0], []]),
		}
	)
	rec = prepbufr_records(flat, "ADPSFC")
	assert rec["pob"][0] == 950.0
	assert rec["vob"][0] == -2.0
	assert rec["tob"].tolist() == [5.0, 6.0]


def test_prepbufr_records_drop_zero_pressure_and_keep_kelvin_sst() -> None:
	"""Pressure of zero is missing. Both NNJA and live marine records use kelvin."""
	table = pa.table(
		{
			"MSG_DATE": pa.array([MSG], type=pa.timestamp("ms", tz="UTC")),
			"LAT": pa.array([10.0], type=pa.float32()),
			"LON": pa.array([20.0], type=pa.float32()),
			"ELV": pa.array([0], type=pa.int32()),
			"TYP": pa.array([180], type=pa.int32()),
			"OBS_TIME_EPOCH": pa.array([EPOCH], type=pa.int64()),
			"P___INFO.P__EVENT.POB": pa.array([[0.0]]),
			"PMSL_SEQ.PMO": pa.array([1012.0]),
			"SST_INFO.SSTEVENT.SST1": pa.array([[300.15]]),
		}
	)
	rec = prepbufr_records(table, "SFCSHP")
	assert np.isnan(rec["pob"][0])
	assert rec["pmo"][0] == 1012.0
	assert rec["sst"][0] == pytest.approx(300.15)
