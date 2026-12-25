"""Tests for the BUFR extractor helpers."""

from __future__ import annotations

import numpy as np

from bbdop.bufr_extract import accepted_values, report_position, satellite_channels, sensible_temperature


class FakeBufr:
	"""A loaded BUFR subset with fixed answers."""

	def __init__(self, plain: dict[str, np.ndarray], repeated: dict[str, np.ndarray] | None = None) -> None:
		"""Store the answers for plain and repeated reads."""
		self.plain = plain
		self.repeated = repeated or {}

	def read_subset(self, mnemonics: str, rep: bool = False, events: bool = False) -> np.ndarray:
		"""Return the stored answer."""
		return (self.repeated if rep else self.plain)[mnemonics]


def test_satellite_channels_reads_every_channel() -> None:
	"""TMBR is a repeated field. A plain read gives only channel 1."""
	bufr = FakeBufr({"TMBR": np.array([[150.0]])}, {"TMBR": np.array([[150.0, 160.0, np.nan, 240.0, 250.0]])})
	row = satellite_channels(bufr, "TMBR", 5)
	assert row[0] == 150.0
	assert np.isnan(row[2])
	assert row[4] == 250.0


def test_report_position_accepts_high_resolution_names() -> None:
	"""GOES winds and ATMS store their position as CLATH and CLONH."""
	bufr = FakeBufr({"CLAT CLON CLATH CLONH": np.array([[np.nan], [np.nan], [35.1], [-97.2]])})
	assert report_position(bufr) == (35.1, -97.2)


def test_sensible_temperature_undoes_virtual_correction() -> None:
	"""Program code 8 marks a virtual temperature. The event below it holds the sensible temperature."""
	virtual = np.array([[21.5, 20.0], [20.0, np.nan]])
	codes = np.array([[8.0, 1.0], [1.0, np.nan]])
	assert sensible_temperature(virtual, codes).tolist() == [20.0, 20.0]


def test_accepted_values_drops_failed_quality_marks() -> None:
	"""Marks 8 and 10 to 15 are failures. Mark 9 only means the analysis does not use the report."""
	out = accepted_values(np.arange(5.0), np.array([2.0, 9.0, 8.0, 13.0, np.nan]))
	assert np.isfinite(out).tolist() == [True, True, False, False, True]
