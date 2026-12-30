import json
import subprocess
import sys
from pathlib import Path

import pytest

import machine_config


def test_default_config_lives_in_visiongraph_directory():
    # conftest monkeypatches CONFIG_PATH, so check a fresh interpreter.
    result = subprocess.run(
        [sys.executable, "-c", "import machine_config; print(machine_config.CONFIG_PATH)"],
        cwd=Path(machine_config.__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(result.stdout.strip()) == Path(machine_config.__file__).resolve().parent / "machine.json"


def test_missing_file_returns_none(tmp_path):
    assert machine_config.load_marker_area(tmp_path / "machine.json") is None


def test_save_and_load_round_trip(tmp_path):
    path = tmp_path / "machine.json"
    machine_config.save_marker_area(210, 297, path)
    assert machine_config.load_marker_area(path) == (210.0, 297.0)


def test_save_preserves_other_defaults(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"camera_id": "2"}), encoding="utf-8")
    machine_config.save_marker_area(210, 297, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["camera_id"] == "2"
    assert payload["marker_width_mm"] == 210.0


def test_invalid_dimensions_rejected(tmp_path):
    with pytest.raises(ValueError):
        machine_config.save_marker_area(0, 297, tmp_path / "machine.json")
    with pytest.raises(ValueError):
        machine_config.save_marker_area(210, float("inf"), tmp_path / "machine.json")


def test_corrupt_file_raises(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text("not json", encoding="utf-8")
    with pytest.raises(ValueError):
        machine_config.load_marker_area(path)


def test_partial_file_raises(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"marker_width_mm": 210}), encoding="utf-8")
    with pytest.raises(ValueError):
        machine_config.load_marker_area(path)


def test_camera_id_round_trip_and_preserves_marker(tmp_path):
    path = tmp_path / "machine.json"
    assert machine_config.load_camera_id(path) is None
    machine_config.save_marker_area(210, 297, path)
    machine_config.save_camera_id("2", path)
    assert machine_config.load_camera_id(path) == "2"
    assert machine_config.load_marker_area(path) == (210.0, 297.0)


def test_camera_id_empty_rejected(tmp_path):
    with pytest.raises(ValueError):
        machine_config.save_camera_id("  ", tmp_path / "machine.json")


def test_stream_setup_round_trip_and_preserves_other_defaults(tmp_path):
    path = tmp_path / "machine.json"
    assert machine_config.load_stream_setup(path) is None
    machine_config.save_camera_id("2", path)
    machine_config.save_stream_setup((960, 720), 30, "gl", path)
    assert machine_config.load_stream_setup(path) == {
        "resolution": "960x720",
        "fps": 30,
        "grayscale_mode": "gl",
    }
    assert machine_config.load_camera_id(path) == "2"


def test_stream_setup_colour_alias_and_invalid_mode(tmp_path):
    path = tmp_path / "machine.json"
    machine_config.save_stream_setup("1280x720", 30, "colour", path)
    assert machine_config.load_stream_setup(path)["grayscale_mode"] == "color"
    with pytest.raises(ValueError):
        machine_config.save_stream_setup("1280x720", 30, "gray", path)
