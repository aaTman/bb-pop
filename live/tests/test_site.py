"""Tests for the settings of the GPU machine."""

import json
from pathlib import Path

from bbdop.site import Site, load_site


def test_load_site_reads_local_settings(tmp_path: Path) -> None:
	"""A local file sets the machine. A missing file gives example settings."""
	path = tmp_path / "site.json"
	assert load_site(path) == Site()
	path.write_text(json.dumps({"ssh_host": "box", "enter": "docker exec model", "data_root": "/data1"}))
	assert load_site(path) == Site(ssh_host="box", enter="docker exec model", data_root="/data1")
