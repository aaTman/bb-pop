"""Read NNJA-AI v2 Parquet tables from public GCS and turn them into BB-DOP observation records.

The record dictionaries match the ones that bbdop.bufr_extract writes for live NOMADS files.
This lets the training code reuse the gridding helpers of bbdop.live_nomads.
"""

from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

NNJA_ROOT = "nnja-ai/data/v2"
MISSING_LIMIT = 1.0e10
PREPBUFR_KINDS = {"ADPSFC": 0, "ADPUPA": 1, "AIRCAR": 2, "AIRCFT": 3, "SFCSHP": 4}
LEVEL_COLUMNS = ("PRSLEVEL", "PRSLEVLA")
LEVEL_FIELDS = {
	"pob": "P___INFO.P__EVENT.POB",
	"zob": "Z___INFO.Z__EVENT.ZOB",
	"tob": "T___INFO.T__EVENT.TOB",
	"tdo": "Q___INFO.TDO",
	"uob": "W___INFO.W__EVENT.UOB",
	"vob": "W___INFO.W__EVENT.VOB",
}
SWATH_TABLES = {
	"amsua": ("amsua/1bamua/NC021023", "1bamua.NC021023"),
	"mhs": ("mhs/1bmhs/NC021027", "1bmhs.NC021027"),
	"himawari": ("geo/ahicsr/NC021044", "ahicsr.NC021044"),
}


def clean(values: np.ndarray) -> np.ndarray:
	"""Convert values to float64 and replace BUFR missing markers with NaN.

	Args:
		values: Numeric array.

	Returns:
		A float64 array in which missing values are NaN.
	"""
	out = np.asarray(values, dtype=np.float64)
	return np.where(np.abs(out) > MISSING_LIMIT, np.nan, out)


def to_numpy(array: pa.Array | pa.ChunkedArray) -> np.ndarray:
	"""Convert a numeric Arrow array to float64 with NaN for nulls.

	Args:
		array: Numeric Arrow array.

	Returns:
		A float64 numpy array.
	"""
	return clean(pc.cast(array, pa.float64()).to_numpy(zero_copy_only=False))


def combine(array: pa.Array | pa.ChunkedArray) -> pa.Array:
	"""Join the chunks of an Arrow array.

	Args:
		array: Arrow array or chunked array.

	Returns:
		One contiguous array.
	"""
	return array.combine_chunks() if isinstance(array, pa.ChunkedArray) else array


def first_of_list(array: pa.Array | pa.ChunkedArray) -> np.ndarray:
	"""Return the first element of each list.

	Args:
		array: Arrow list array.

	Returns:
		A float64 array. Empty and null lists give NaN.
	"""
	lists = combine(array)
	offsets = lists.offsets.to_numpy()
	values = to_numpy(lists.values)
	lengths = np.diff(offsets)
	out = np.full(lengths.size, np.nan)
	has = lengths > 0
	out[has] = values[offsets[:-1][has]]
	return out


def struct_field(array: pa.Array | pa.ChunkedArray, path: list[str]) -> pa.Array | pa.ChunkedArray:
	"""Select a field inside a struct array.

	Args:
		array: Arrow struct array.
		path: Field names from the outer struct to the wanted field.

	Returns:
		The selected field as an Arrow array.
	"""
	return pc.struct_field(array, path)  # pyrefly: ignore [missing-attribute]


def get_path(table: pa.Table, path: str) -> pa.ChunkedArray | pa.Array:
	"""Select a nested field with a dotted path.

	Args:
		table: Arrow table.
		path: Dotted column path such as "P___INFO.P__EVENT.POB".

	Returns:
		The selected Arrow array.
	"""
	if path in table.column_names:
		return table[path]
	head, *rest = path.split(".")
	column = table[head]
	return struct_field(column, rest) if rest else column


def has_path(table: pa.Table, path: str) -> bool:
	"""Check whether a dotted path exists in a table.

	Args:
		table: Arrow table.
		path: Dotted column path.

	Returns:
		True if the table has the flat column or the top-level struct column.
	"""
	return path in table.column_names or path.split(".")[0] in table.column_names


def scalar_column(table: pa.Table, path: str) -> np.ndarray:
	"""Read a per-report value. A list of events gives its first event.

	Args:
		table: Arrow table.
		path: Dotted column path.

	Returns:
		A float64 array with one value per row. The column is NaN if the table has no such column.
	"""
	if not has_path(table, path):
		return np.full(table.num_rows, np.nan)
	column = get_path(table, path)
	if pa.types.is_list(column.type):
		return first_of_list(column)
	return to_numpy(column)


def level_column(array: pa.Array | pa.ChunkedArray) -> tuple[np.ndarray, np.ndarray]:
	"""Read a per-level value. A list of events gives its first event.

	Args:
		array: Arrow array with one list of levels for each row.

	Returns:
		The flat level values and the offsets of the rows.
	"""
	rows = combine(array)
	levels = rows.values
	if pa.types.is_list(levels.type):
		return first_of_list(levels), rows.offsets.to_numpy()
	return to_numpy(levels), rows.offsets.to_numpy()


def align_levels(values: np.ndarray, offsets: np.ndarray, ref_offsets: np.ndarray) -> np.ndarray:
	"""Align a per-level column with the level layout of a reference column.

	Args:
		values: Flat level values of the column.
		offsets: Row offsets of the column.
		ref_offsets: Row offsets of the reference column.

	Returns:
		Values with the layout of the reference. Levels the column does not have are NaN.
	"""
	ref_len = np.diff(ref_offsets)
	total = int(ref_offsets[-1] - ref_offsets[0])
	row = np.repeat(np.arange(ref_len.size), ref_len)
	pos = np.arange(total) - (ref_offsets[:-1] - ref_offsets[0])[row]
	have = pos < np.diff(offsets)[row]
	idx = np.clip(offsets[:-1][row] + pos, 0, max(values.size - 1, 0))
	out = np.full(total, np.nan)
	if values.size:
		out[have] = values[idx[have]]
	return out


def prepbufr_records(table: pa.Table, table_name: str) -> dict[str, np.ndarray]:
	"""Convert an NNJA prepbufr table to flat report records.

	Args:
		table: Table with the columns of a conv/prepbufr subset.
		table_name: Subset name: ADPSFC, ADPUPA, AIRCAR, AIRCFT, or SFCSHP.

	Returns:
		Flat arrays with the keys of bbdop.bufr_extract.extract_prepbufr.
	"""
	kind = PREPBUFR_KINDS[table_name]
	time = to_numpy(table["OBS_TIME_EPOCH"])
	lat = to_numpy(table["LAT"])
	lon = to_numpy(table["LON"])
	elv = to_numpy(table["ELV"])
	typ = to_numpy(table["TYP"])
	level_name = next((c for c in LEVEL_COLUMNS if any(n.split(".")[0] == c for n in table.column_names)), None)
	nan = np.full(table.num_rows, np.nan)
	if level_name is None:
		cols = {key: scalar_column(table, path) for key, path in LEVEL_FIELDS.items()}
		cols["pmo"] = scalar_column(table, "PMSL_SEQ.PMO") if kind == 4 else nan
		cols["sst"] = scalar_column(table, "SST_INFO.SSTEVENT.SST1") if kind == 4 else nan
		head = {"time": time, "lat": lat, "lon": lon, "elv": elv, "typ": typ}
	else:
		flat: dict[str, tuple[np.ndarray, np.ndarray]] = {}
		for key, path in LEVEL_FIELDS.items():
			flat[key] = level_column(get_path(table, f"{level_name}.{path}"))
		ref_offsets = flat["pob"][1]
		cols = {key: align_levels(v, o, ref_offsets) for key, (v, o) in flat.items()}
		lengths = np.diff(ref_offsets)
		row = np.repeat(np.arange(lengths.size), lengths)
		head = {"time": time[row], "lat": lat[row], "lon": lon[row], "elv": elv[row], "typ": typ[row]}
		cols["pmo"] = np.full(row.size, np.nan)
		cols["sst"] = np.full(row.size, np.nan)
		drift_cols = [
			align_levels(*level_column(get_path(table, f"{level_name}.DRFTINFO.{name}")), ref_offsets)
			for name in ("XDR", "YDR", "HRDR")
		]
		if kind == 1:
			xdr, ydr, hrdr = drift_cols
			base = to_numpy(pc.cast(table["MSG_DATE"], pa.timestamp("s")).cast(pa.int64()))[row]
			head["lon"] = np.where(np.isnan(xdr), head["lon"], xdr)
			head["lat"] = np.where(np.isnan(ydr), head["lat"], ydr)
			head["time"] = np.where(np.isnan(hrdr), head["time"], base + hrdr * 3600.0)
	n = head["time"].size
	cols["pob"] = np.where(cols["pob"] > 0.0, cols["pob"], np.nan)
	return {
		"rec": np.zeros(n),
		"kind": np.full(n, kind, dtype=np.float64),
		"typ": head["typ"],
		"lat": head["lat"],
		"lon": head["lon"],
		"time": head["time"],
		"elv": head["elv"],
		"pob": cols["pob"],
		"zob": cols["zob"],
		"tob": cols["tob"],
		"tdo": cols["tdo"],
		"uob": cols["uob"],
		"vob": cols["vob"],
		"pmo": cols["pmo"],
		"sst": cols["sst"],
	}


def swath_records(table: pa.Table, product: str) -> dict[str, np.ndarray]:
	"""Convert an NNJA radiance table to head and brightness temperature arrays.

	Args:
		table: Table of amsua, mhs, or himawari reports.
		product: Product name: amsua, mhs, or himawari.

	Returns:
		A dict with head (time, lat, lon, SAID, then angles) and tmb (one column per channel).
	"""
	time = to_numpy(table["OBS_TIME_EPOCH"])
	lat = to_numpy(table["LAT"])
	lon = to_numpy(table["LON"])
	if product == "himawari":
		said = to_numpy(struct_field(table["SIDGRSEQ"], ["SAID"]))
		tmb_list = struct_field(table["RPSEQ11"], ["TMBRST"])
		angles = [
			to_numpy(table["SAZA"]),
			to_numpy(table["SOZA"]),
			np.full(time.size, np.nan),
			np.full(time.size, np.nan),
		]
	else:
		said = to_numpy(table["SAID"])
		tmb_list = struct_field(table["BRITCSTC"], ["TMBR"])
		angles = [to_numpy(table[name]) for name in ("SAZA", "SOZA", "SOLAZI", "BEARAZ")]
	lists = combine(tmb_list)
	width = lists.type.list_size
	tmb = to_numpy(lists.values).reshape(-1, width)
	head = np.column_stack([time, lat, lon, said, *angles])
	return {"head": head, "tmb": tmb}


def read_nnja_day(fs: object, table_path: str, file_stem: str, date: str, columns: list[str] | None = None) -> pa.Table:
	"""Read one day of an NNJA-AI v2 table.

	Args:
		fs: A gcsfs-like file system with an open method.
		table_path: Table path below the v2 root, such as "conv/prepbufr/ADPSFC".
		file_stem: Parquet file stem, such as "prepbufr.ADPSFC".
		date: Observation date as YYYY-MM-DD.
		columns: Columns to read. Dotted names select nested fields and keep the dotted name. None reads all.

	Returns:
		The table of that day.
	"""
	path = f"{NNJA_ROOT}/{table_path}/OBS_DATE={date}/{file_stem}.parquet"
	with fs.open(path, "rb") as handle:  # pyrefly: ignore [missing-attribute]
		table = pq.read_table(handle, columns=columns)
	if columns is not None:
		table = table.rename_columns(columns)
	return table


def prepbufr_columns(table_name: str) -> list[str]:
	"""List the dotted columns that prepbufr_records needs.

	Args:
		table_name: Subset name: ADPSFC, ADPUPA, AIRCAR, AIRCFT, or SFCSHP.

	Returns:
		Column names for pyarrow.
	"""
	base = ["MSG_DATE", "LAT", "LON", "ELV", "TYP", "OBS_TIME_EPOCH"]
	if table_name in ("ADPUPA", "AIRCAR", "AIRCFT"):
		level = "PRSLEVEL" if table_name == "ADPUPA" else "PRSLEVLA"
		paths = [*LEVEL_FIELDS.values(), "DRFTINFO.XDR", "DRFTINFO.YDR", "DRFTINFO.HRDR"]
		return [*base, *(f"{level}.{p}" for p in paths)]
	extra = ["PMSL_SEQ.PMO", "SST_INFO.SSTEVENT.SST1"] if table_name == "SFCSHP" else []
	return [*base, *LEVEL_FIELDS.values(), *extra]
