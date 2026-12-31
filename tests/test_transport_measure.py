import transport_measure as tm

ST = {"h264Pipeline": "camera2", "grayscaleMode": "gl"}


def reasons(**kw):
    base = dict(mode="gl", spread_max=0.0, st=dict(ST), enc=30.0, dec=29.9, frames=900)
    base.update(kw)
    return tm.integrity_reasons(**base)


def test_clean_cell_valid():
    assert reasons() == []


def test_quality_failures_are_valid_measurements():
    # Decoder lag, fake gray, below-target: honest numbers, bad settings.
    # The chooser judges these from raw values; integrity stays valid.
    assert reasons(dec=16.5, enc=19.7) == []
    assert reasons(spread_max=45.8) == []
    assert reasons(dec=19.3, enc=19.3) == []


def test_backlog_invalid():
    assert any("backlog" in r for r in reasons(dec=37.2, enc=9.5))


def test_mode_mismatch_invalid():
    st = {"h264Pipeline": "camera2", "grayscaleMode": "mono"}
    assert any("mismatch" in r for r in reasons(st=st))


def test_camerax_fallback_invalid():
    st = {"h264Pipeline": "camerax", "grayscaleMode": "gl"}
    assert any("CameraX" in r for r in reasons(st=st))


def test_stats_unavailable_invalid():
    assert reasons(st={}) == ["stats unavailable"]


def test_stall_and_empty_invalid():
    r = reasons(frames=0, stalled=True)
    assert any("stall" in x for x in r)
    assert any("empty" in x for x in r)


def test_gray_unmeasured_invalid():
    assert any("unmeasured" in r for r in reasons(spread_max=None))


def test_colour_mode_mismatch_invalid():
    st = {"h264Pipeline": "camera2", "grayscaleMode": "gl"}
    assert any("mismatch" in r for r in reasons(mode="colour", st=st))
