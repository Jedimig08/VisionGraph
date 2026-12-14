import json
import tempfile
import unittest
from pathlib import Path

import state_store


class StateStoreTests(unittest.TestCase):
    def test_write_and_read_state_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "vision_state.json"
            state_store.write_state(path, {"pose": {"valid": True}})

            self.assertEqual(
                state_store.StateReader(path).read(),
                {"pose": {"valid": True}},
            )

    def test_reader_caches_until_file_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vision_state.json"
            state_store.write_state(path, {"pose": {"valid": False}})
            reader = state_store.StateReader(path)
            first = reader.read()

            self.assertIs(reader.read(), first)

            state_store.write_state(path, {"pose": {"valid": True}})
            self.assertEqual(reader.read(), {"pose": {"valid": True}})

    def test_reader_returns_none_for_missing_or_invalid_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing.json"
            self.assertIsNone(state_store.StateReader(path).read())

            path.write_text("not json", encoding="utf-8")
            self.assertIsNone(state_store.StateReader(path).read())

    def test_atomic_write_replaces_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "debug.jpg"
            state_store.atomic_write_bytes(path, b"first")
            state_store.atomic_write_bytes(path, b"second")

            self.assertEqual(path.read_bytes(), b"second")

    def test_atomic_write_uses_a_unique_temp_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "vision_state.json"
            shared = path.with_suffix(path.suffix + ".tmp")
            shared.write_bytes(b"another writer")

            state_store.atomic_write_bytes(path, b"fresh")

            self.assertEqual(path.read_bytes(), b"fresh")
            self.assertEqual(shared.read_bytes(), b"another writer")


if __name__ == "__main__":
    unittest.main()
