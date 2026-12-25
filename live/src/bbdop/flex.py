"""FlexAttention settings for GPUs with small shared memory."""

from __future__ import annotations

import functools
from typing import Any

import torch

SMALL_SHARED_MEMORY = 131072  # bytes. Below this, the default Triton blocks do not fit (RTX 3090: 101376).


def flex_kernel_options(shared_memory: int) -> dict[str, int]:
	"""Choose FlexAttention kernel options for a GPU.

	Args:
		shared_memory: Largest shared memory per block on the GPU, in bytes.

	Returns:
		Smaller blocks for GPUs with small shared memory. An empty dict (torch defaults) otherwise.
	"""
	if shared_memory < SMALL_SHARED_MEMORY:
		return {"BLOCK_M": 64, "BLOCK_N": 64}
	return {}


def configure_flex(device: str) -> dict[str, int]:
	"""Make the bbpop compiled FlexAttention fit the GPU.

	Does nothing on CPU or when the default blocks fit.

	Args:
		device: Torch device name, such as "cuda:0" or "cpu".

	Returns:
		The kernel options that were set. Empty when none were needed.
	"""
	if not device.startswith("cuda"):
		return {}
	props: Any = torch.cuda.get_device_properties(torch.device(device))
	options = flex_kernel_options(props.shared_memory_per_block_optin)
	if options:
		from bbpop.model import graph as bbpop_graph
		from torch.nn.attention.flex_attention import flex_attention

		graph: Any = bbpop_graph
		graph._flex()  # sets the dynamo recompile limits
		kernel_options: Any = options
		flex: Any = functools.partial(flex_attention, kernel_options=kernel_options)
		graph._FLEX = torch.compile(flex, dynamic=False)
	return options
