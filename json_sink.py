"""Sink that writes the unified pose state JSON consumed by the phone viewer."""

import time

import snapshot
import state_store


class JsonSink:
    def __init__(self, path, error=None):
        self.path = path
        self.error = error

    def handle(self, step, frame=None):
        payload = snapshot.pose_payload(step.estimate, step.result)
        state_store.write_state(
            self.path,
            snapshot.state_payload(payload, self.error, time.time()),
        )
        return True
