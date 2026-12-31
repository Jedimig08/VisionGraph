import struct

import sources


def header(seq=7, capture_ns=1_000_000_000, dequeue_ns=1_100_000_000, config=False):
    return struct.pack(">4sBBHqqq", b"VGTS", 1, 1 if config else 0, 0,
                       seq, capture_ns, dequeue_ns)


def test_split_header():
    stamp, payload = sources.split_timestamp_header(header() + b"\x00\x00\x00\x01\x67")
    assert stamp == {"seq": 7, "capture_ns": 1_000_000_000,
                     "dequeue_ns": 1_100_000_000, "config": False}
    assert payload == b"\x00\x00\x00\x01\x67"


def test_no_header_passthrough():
    raw = b"\x00\x00\x00\x01\x67\x64"
    stamp, payload = sources.split_timestamp_header(raw)
    assert stamp is None and payload == raw


def test_config_flag():
    stamp, _ = sources.split_timestamp_header(header(config=True, capture_ns=0) + b"x" * 40)
    assert stamp["config"] is True


def test_age_attributes():
    src = sources.H264WebSocketSource.__new__(sources.H264WebSocketSource)
    capture = sources.boottime_now_ns() - 130_000_000
    src._note_stamp({"seq": 3, "capture_ns": capture,
                     "dequeue_ns": capture + 110_000_000, "config": False})
    assert src.last_frame_seq == 3
    assert 125 < src.last_frame_age_ms < 140
    assert src.last_frame_encode_age_ms == 110.0
    src._note_stamp(None)
    assert src.last_frame_age_ms is None
