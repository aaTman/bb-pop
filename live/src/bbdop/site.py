"""Settings of the GPU machine that runs the forecasts."""

import dataclasses
import json
from pathlib import Path

SITE_PATH = Path(__file__).resolve().parents[2] / "instance" / "site.json"


@dataclasses.dataclass(frozen=True)
class Site:
	"""Where the forecasts run.

	Attributes:
		ssh_host: SSH name of the Proxmox host that has the GPUs.
		container: ID of the container that runs the model.
		data_root: Directory on the host that the container sees as /data.
	"""

	ssh_host: str = "gpu-host"
	container: int = 100
	data_root: str = "/srv/bbdop-data"


def load_site(path: Path = SITE_PATH) -> Site:
	"""Read the local settings. Git ignores the file, so each machine keeps its own.

	Args:
		path: JSON file with any of the Site fields.

	Returns:
		The settings, with example values for missing fields.
	"""
	return Site(**json.loads(path.read_text())) if path.is_file() else Site()
