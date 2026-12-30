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
    machine_config.save_marker_area(210, 297, path)
    machine_config.save_stream_setup((960, 720), 30, path)
    assert machine_config.load_stream_setup(path) == {
        "resolution": "960x720",
        "fps": 30,
    }
    assert machine_config.load_camera_id(path) == "2"
    assert machine_config.load_marker_area(path) == (210.0, 297.0)


def test_stream_modes_by_resolution_round_trip(tmp_path):
    path = tmp_path / "machine.json"
    assert machine_config.load_stream_modes_by_resolution(path) == {}
    modes = {"640x480": "gl", "960x720": "mono", "1280x720": "color"}
    machine_config.save_stream_modes_by_resolution(modes, path)
    assert machine_config.load_stream_modes_by_resolution(path) == modes
    assert "stream_setup" not in json.loads(path.read_text(encoding="utf-8"))


def test_legacy_stream_setup_migrates_and_is_removed_on_save(tmp_path):
    path = tmp_path / "machine.json"
    legacy = {
        "camera_id": "2",
        "marker_width_mm": 210.0,
        "marker_height_mm": 297.0,
        "stream_setup": {
            "fps": 30,
            "grayscale_mode": "gl",
            "resolution": "960x720",
        },
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert machine_config.load_stream_setup(path) == {
        "resolution": "960x720",
        "fps": 30,
    }
    assert machine_config.load_stream_modes_by_resolution(path) == {
        "960x720": "gl"
    }
    machine_config.save_stream_config("1920x1440", 30, {"960x720": "gl"}, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["stream_setup"] == {"resolution": "1920x1440", "fps": 30}
    assert "grayscale_mode" not in payload["stream_setup"]
    assert payload["stream_modes_by_resolution"] == {"960x720": "gl"}
    assert payload["camera_id"] == "2"
    assert payload["marker_width_mm"] == 210.0
    assert payload["marker_height_mm"] == 297.0


def test_save_stream_setup_removes_legacy_mode(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(
        json.dumps({
            "stream_setup": {
                "resolution": "960x720",
                "fps": 30,
                "grayscale_mode": "gl",
            }
        }),
        encoding="utf-8",
    )
    machine_config.save_stream_setup("1280x720", 30, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "grayscale_mode" not in payload["stream_setup"]
    assert "stream_modes_by_resolution" not in payload


def test_stream_mode_aliases_and_invalid_values(tmp_path):
    path = tmp_path / "machine.json"
    machine_config.save_stream_modes_by_resolution(
        {"1280x720": "colour", "960x720": "off"}, path
    )
    assert machine_config.load_stream_modes_by_resolution(path) == {
        "1280x720": "color",
        "960x720": "color",
    }
    for bad in ("gray", "true", "", None):
        with pytest.raises(ValueError):
            machine_config.save_stream_modes_by_resolution({"960x720": bad}, path)
    for bad_resolution in ("960", "960x", "abcx720", "0x720"):
        with pytest.raises(ValueError):
            machine_config.save_stream_modes_by_resolution(
                {bad_resolution: "gl"}, path
            )
    with pytest.raises(ValueError):
        machine_config.save_stream_setup("960x720", 0, path)
    with pytest.raises(ValueError):
        machine_config.save_stream_setup("960x720", float("inf"), path)
    for bad_setup in ("gl", {"resolution": "960x720"}, {"fps": 30}):
        path.write_text(json.dumps({"stream_setup": bad_setup}), encoding="utf-8")
        with pytest.raises(ValueError):
            machine_config.load_stream_setup(path)
    legacy_gray = {"stream_setup": {"resolution": "960x720", "fps": 30, "grayscale_mode": "gray"}}
    path.write_text(json.dumps(legacy_gray), encoding="utf-8")
    with pytest.raises(ValueError):
        machine_config.load_stream_modes_by_resolution(path)


def test_non_object_mode_table_rejected(tmp_path):
    path = tmp_path / "machine.json"
    for bad in (["gl"], "gl", 3):
        path.write_text(
            json.dumps({"stream_modes_by_resolution": bad}), encoding="utf-8"
        )
        with pytest.raises(ValueError):
            machine_config.load_stream_modes_by_resolution(path)
    with pytest.raises(ValueError):
        machine_config.save_stream_modes_by_resolution(["gl"], path)


def test_save_stream_config_validates_before_writing(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"camera_id": "2"}), encoding="utf-8")
    with pytest.raises(ValueError):
        machine_config.save_stream_config(
            "960x720", 30, {"960x720": "gray"}, path
        )
    assert json.loads(path.read_text(encoding="utf-8")) == {"camera_id": "2"}
    machine_config.save_stream_config("960x720", 30, {"960x720": "gl"}, path)
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "camera_id": "2",
        "stream_setup": {"resolution": "960x720", "fps": 30},
        "stream_modes_by_resolution": {"960x720": "gl"},
    }
