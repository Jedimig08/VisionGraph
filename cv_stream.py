"""Deprecated compatibility shim.

The live entrypoint is now ``visiongraph.py``.  This module remains so older
scripts and the existing tests keep working; it re-exports the shared overlay
and pipeline helpers and keeps the legacy ``cv2.VideoCapture`` opener.
"""

import os
import time

os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2

import overlay
import pipeline

STREAM_RETRY_SECONDS = 3.0

configure_aruco_params = overlay.configure_aruco_params
merge_marker_ids = overlay.merge_marker_ids
make_tracker = pipeline.make_tracker
make_pose_estimator = pipeline.make_pose_estimator
confirm_calibration_key = pipeline.confirm_calibration_key
limit_rect_pixels = overlay.limit_rect_pixels
draw_tracking_status = overlay.draw_tracking_status
draw_pose_status = overlay.draw_pose_status
prepare_display_frame = overlay.prepare_display_frame


def open_stream(stream_url):
    while True:
        stream = cv2.VideoCapture(stream_url)
        if stream.isOpened():
            break
        stream.release()
        print(
            f"Unable to open camera stream: {stream_url}. "
            f"Retrying in {STREAM_RETRY_SECONDS:g} seconds..."
        )
        time.sleep(STREAM_RETRY_SECONDS)

    if stream.set(cv2.CAP_PROP_BUFFERSIZE, 1):
        print("Capture backend accepted a one-frame buffer request")
    else:
        print("Capture backend does not support setting the buffer size")

    autofocus_property = getattr(cv2, "CAP_PROP_AUTOFOCUS", None)
    if autofocus_property is not None:
        if stream.set(autofocus_property, 0):
            print("Disabled camera autofocus to keep focus consistent")
        else:
            print("Capture backend does not support locking camera focus")

    exposure_property = getattr(cv2, "CAP_PROP_AUTO_EXPOSURE", None)
    if exposure_property is not None:
        if stream.set(exposure_property, 0.25):
            print("Requested manual exposure to keep brightness consistent")
        else:
            print("Capture backend does not support locking camera exposure")
    return stream


def main(argv=None):
    import visiongraph

    return visiongraph.main(argv)


if __name__ == "__main__":
    main()
