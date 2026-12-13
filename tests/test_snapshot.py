import unittest
from types import SimpleNamespace

import snapshot


class EmptyPoseTests(unittest.TestCase):
    def test_empty_pose_reports_reason_and_blank_values(self):
        pose = snapshot.empty_pose("waiting")

        self.assertEqual(pose["reason"], "waiting")
        self.assertFalse(pose["valid"])
        self.assertIsNone(pose["x_mm"])
        self.assertEqual(pose["detected_ids"], [])
        self.assertEqual(pose["missing_ids"], [])


class PosePayloadTests(unittest.TestCase):
    def test_pose_payload_maps_estimate_and_result(self):
        estimate = SimpleNamespace(
            valid=True,
            reason="live",
            x_mm=12.5,
            y_mm=-3.0,
            angle_deg=1.25,
            reliability=0.9,
            predicted=False,
        )
        result = SimpleNamespace(
            calibrated=True,
            calibration_pending=False,
            calibration_confirmed=True,
            live={4, 2},
            missing=[0, 1],
        )

        payload = snapshot.pose_payload(estimate, result)

        self.assertTrue(payload["valid"])
        self.assertEqual(payload["x_mm"], 12.5)
        self.assertEqual(payload["detected_ids"], [2, 4])
        self.assertEqual(payload["missing_ids"], [0, 1])
        self.assertTrue(payload["calibration_confirmed"])

    def test_state_payload_wraps_pose_and_keeps_timestamp(self):
        payload = snapshot.state_payload({"valid": True}, error="boom", updated_at=7)

        self.assertEqual(payload["pose"], {"valid": True})
        self.assertEqual(payload["error"], "boom")
        self.assertEqual(payload["updated_at"], 7)

    def test_state_payload_defaults_timestamp(self):
        payload = snapshot.state_payload({"valid": True})

        self.assertIsInstance(payload["updated_at"], float)


if __name__ == "__main__":
    unittest.main()
