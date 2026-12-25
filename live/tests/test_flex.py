"""Tests for FlexAttention kernel options on GPUs with small shared memory."""

from bbdop.flex import SMALL_SHARED_MEMORY, configure_flex, flex_kernel_options


def test_small_shared_memory_gets_smaller_blocks() -> None:
	"""An RTX 3090 (101376 B of shared memory) must use 64 x 64 blocks."""
	assert flex_kernel_options(101376) == {"BLOCK_M": 64, "BLOCK_N": 64}


def test_large_shared_memory_keeps_defaults() -> None:
	"""An A100 (166912 B) or H100 (232448 B) keeps the torch default kernel options."""
	assert flex_kernel_options(166912) == {}
	assert flex_kernel_options(232448) == {}


def test_threshold_is_exclusive() -> None:
	"""Exactly the threshold keeps the defaults."""
	assert flex_kernel_options(SMALL_SHARED_MEMORY) == {}
	assert flex_kernel_options(SMALL_SHARED_MEMORY - 1) == {"BLOCK_M": 64, "BLOCK_N": 64}


def test_configure_flex_is_noop_on_cpu() -> None:
	"""CPU runs do not use FlexAttention."""
	assert configure_flex("cpu") == {}
