"""OpenCV window sink for the PC (render mode)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts")

import cv2

import overlay
from vision import pipeline as pipeline_module


class WindowSink:
    def __init__(
        self,
        pipeline,
        marker_area,
        working_area,
        on_reset=None,
        window_name="Stream",
    ):
        self.pipeline = pipeline
        self.marker_area = marker_area
        self.working_area = working_area
        self.on_reset = on_reset
        self.window_name = window_name
        self.fullscreen = True
        self.show_full_frame = False
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )

    def render(
        self, step, frame, stream_fps=None, roi_debug=None, force_full_frame=False
    ):
        show_full_frame = self.show_full_frame or force_full_frame
        display = overlay.prepare_display_frame(
            frame,
            step.result,
            show_full_frame,
            step.estimate,
            self.marker_area,
            self.working_area,
            roi_debug=roi_debug,
        )
        if show_full_frame or step.result.calibration is None:
            view_label = "View: full camera frame"
        elif getattr(step.result, "calibration_confirmed", False):
            view_label = "View: calibrated area (locked)"
        else:
            view_label = "View: calibrated area"
        frame_height = display.shape[0]
        view_y = max(25, frame_height - 48)
        rate_y = max(25, frame_height - 18)
        cv2.putText(
            display,
            view_label,
            (20, view_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if stream_fps is not None:
            cv2.putText(
                display,
                f"Live rate: {stream_fps:.1f} FPS",
                (20, rate_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
        cv2.imshow(self.window_name, display)
        return display

    def handle_key(self):
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            return False
        if key == ord("f"):
            self.fullscreen = not self.fullscreen
            cv2.setWindowProperty(
                self.window_name,
                cv2.WND_PROP_FULLSCREEN,
                cv2.WINDOW_FULLSCREEN if self.fullscreen else cv2.WINDOW_NORMAL,
            )
        elif key == ord("v"):
            self.show_full_frame = not self.show_full_frame
        elif key == ord("c"):
            print(pipeline_module.confirm_calibration_key(self.pipeline.tracker))
        elif key == ord("r"):
            if self.on_reset is not None:
                self.on_reset()
            else:
                self.pipeline.reset()
            print(
                "Cleared calibration lock and marker history; "
                "collecting observations again"
            )
        return True

    def close(self):
        cv2.destroyAllWindows()
