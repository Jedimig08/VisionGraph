"""Keep tests away from the real machine config on the developer's disk."""

import pytest

import machine_config


@pytest.fixture(autouse=True)
def isolated_machine_config(tmp_path, monkeypatch):
    monkeypatch.setattr(machine_config, "CONFIG_PATH", tmp_path / "machine.json")

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "termux"))
