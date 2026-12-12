from cricketcv.segmentation.shots import Shot, shots_from_cuts
from cricketcv.segmentation.windows import add_fpv_starts, delivery_windows, label_shot

FPS, STRIDE = 25.0, 5


def views(*runs):
    """runs = (view, seconds) -> per-frame predictions every STRIDE frames."""
    out, i = {}, 0
    for v, s in runs:
        for f in range(i, i + int(s * FPS), STRIDE):
            out[f] = (v, 0.9)
        i += int(s * FPS)
    return out, i


def test_zoom_after_wide_start_is_a_delivery_but_tight_start_is_a_replay():
    v, n = views(("fpv", 2), ("replay", 4))
    s = Shot(0, 0, n)
    label_shot(s, v, FPS)
    assert s.view == "fpv"
    v, n = views(("replay", 4), ("closeup", 1))
    s = Shot(0, 0, n)
    label_shot(s, v, FPS)
    assert s.view == "replay"


def test_missed_cut_into_fpv_is_recovered():
    v, n = views(("closeup", 10), ("fpv", 4), ("closeup", 5))
    cuts = add_fpv_starts([], v, n, STRIDE, FPS)
    assert cuts == [250]
    shots = shots_from_cuts(cuts, n)
    for s in shots:
        label_shot(s, v, FPS)
    assert [s.view for s in shots] == ["closeup", "fpv"]


def test_real_cut_is_not_duplicated_and_flicker_is_ignored():
    v, n = views(("closeup", 4), ("fpv", 4))
    assert add_fpv_starts([100], v, n, STRIDE, FPS) == [100]
    v, n = views(("wide_field", 4), ("fpv", 0.4), ("wide_field", 4))
    assert add_fpv_starts([], v, n, STRIDE, FPS) == []


def test_windows_are_capped_when_a_cut_was_missed():
    w = delivery_windows([Shot(0, 0, 2500, "fpv", 1.0)], FPS, 1.2, 12.0)[0]
    assert (w.start, w.end, w.fpv_end) == (0, 300, 200)
