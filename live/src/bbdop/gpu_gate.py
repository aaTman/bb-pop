"""Hook for machines that share their GPUs with other jobs."""

import importlib
from collections.abc import Callable, Sequence
from typing import Protocol, cast

from bbdop.site import load_site

Runner = Callable[[Sequence[str]], str]


class GpuGate(Protocol):
	"""What a sharing module must provide."""

	def check(self, runner: Runner) -> str:
		"""Return the current GPU state. Raise RuntimeError if another job uses the GPUs."""
		...

	def acquire(self, previous: str, runner: Runner) -> None:
		"""Give the GPUs to the model."""
		...

	def release(self, previous: str, runner: Runner) -> None:
		"""Return the GPUs to the state that check found."""
		...


class OpenGate:
	"""Gate for GPUs that only the model uses."""

	def check(self, runner: Runner) -> str:
		"""Report free GPUs.

		Args:
			runner: Command runner (unused).

		Returns:
			The text "free".
		"""
		return "free"

	def acquire(self, previous: str, runner: Runner) -> None:
		"""Do nothing.

		Args:
			previous: State from check (unused).
			runner: Command runner (unused).
		"""

	def release(self, previous: str, runner: Runner) -> None:
		"""Do nothing.

		Args:
			previous: State from check (unused).
			runner: Command runner (unused).
		"""


def load_gate() -> GpuGate:
	"""Load the sharing module that the local settings name.

	Returns:
		The module, or an open gate when the settings name none.
	"""
	name = load_site().gpu_gate
	return cast(GpuGate, importlib.import_module(name)) if name else OpenGate()
