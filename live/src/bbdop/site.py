"""Settings of the GPU machine that runs the forecasts."""

import dataclasses
import json
from pathlib import Path

SITE_PATH = Path(__file__).resolve().parents[2] / "instance" / "site.json"


@dataclasses.dataclass(frozen=True)
class Site:
	"""Where the forecasts run.

	Attributes:
		ssh_host: SSH name of the machine that has the GPUs.
		data_root: Data directory on that machine.
		model_data_root: The same directory as the model sees it. It differs when the model runs in a container.
		enter: Command prefix that runs a command in the model's container. Empty when there is no container.
		owner: Owner (user:group) to set on copied observations. Empty to leave it alone.
		gpu_gate: Module that shares the GPUs with other jobs. Empty when the GPUs are always free.
	"""

	ssh_host: str = "gpu-host"
	data_root: str = "/srv/bbdop-data"
	model_data_root: str = "/srv/bbdop-data"
	enter: str = ""
	owner: str = ""
	gpu_gate: str = ""


def load_site(path: Path | None = None) -> Site:
	"""Read the local settings. Git ignores the file, so each machine keeps its own.

	Args:
		path: JSON file with any of the Site fields. Defaults to SITE_PATH.

	Returns:
		The settings, with example values for missing fields.
	"""
	path = path or SITE_PATH
	return Site(**json.loads(path.read_text())) if path.is_file() else Site()
