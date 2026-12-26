"""Tests for the GPU sharing hook."""

import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from bbdop.gpu_gate import OpenGate, load_gate


def test_gate_is_open_without_a_setting() -> None:
	"""A machine with no sharing module can always run."""
	gate = load_gate()
	assert isinstance(gate, OpenGate)
	assert gate.check(lambda _: pytest.fail("no command needed")) == "free"


def test_gate_loads_the_named_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	"""The local settings can name any importable module."""
	module = ModuleType("my_gate")
	monkeypatch.setitem(sys.modules, "my_gate", module)
	path = tmp_path / "site.json"
	path.write_text(json.dumps({"gpu_gate": "my_gate"}))
	monkeypatch.setattr("bbdop.site.SITE_PATH", path)
	assert load_gate() is module
