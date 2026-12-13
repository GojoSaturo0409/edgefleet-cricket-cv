"""The second stage may only turn normal into leg_bye, and clips run on to the next window at most."""
import numpy as np

from cricketcv import OUTCOMES
from cricketcv.activity.outcome import leg_bye_stage
from cricketcv.activity.video_model import clip_end

LB = OUTCOMES.index("leg_bye")


def test_strong_classes_untouched():
    for k in range(1, len(OUTCOMES)):
        p = np.full(len(OUTCOMES), 0.05)
        p[k] = 0.8
        assert np.array_equal(leg_bye_stage(p, 0.99, 0.2), p)


def test_flip_is_argmax_and_normalised():
    for second in (0.21, 0.5, 0.97):
        for p in ([0.9, 0.02, 0.01, 0.05, 0.02], [0.35, 0.05, 0.3, 0.2, 0.1], [1.0, 0, 0, 0, 0]):
            q = leg_bye_stage(np.array(p), second, 0.2)
            assert q.argmax() == LB and abs(q.sum() - 1) < 1e-9 and (q >= 0).all()


def test_below_threshold_unchanged():
    p = np.array([0.9, 0.02, 0.01, 0.05, 0.02])
    assert np.array_equal(leg_bye_stage(p, 0.2, 0.2), p)


def test_clip_end():
    assert clip_end(0, 75, 400, 25) == 300      # cut short: runs on to 12 s
    assert clip_end(0, 75, 200, 25) == 200      # never into the next window
    assert clip_end(0, 300, 310, 25) == 300     # already full length
    assert clip_end(0, 75, None, 25) == 75      # last window of the video


def test_banner_stays_inside_its_window():
    from cricketcv.pipeline import banner_span

    for sig in (None, 120, 290):
        a, b = banner_span({"start_frame": 0, "end_frame": 300, "umpire_signal_frame": sig}, 75)
        assert 0 <= a < b <= 300 and b - a == 75
    assert banner_span({"start_frame": 10, "end_frame": 60, "umpire_signal_frame": None}, 75) == (10, 60)


def test_can_also_correct_a_four_when_allowed():
    p = np.array([0.1, 0.0, 0.1, 0.8, 0.0])
    assert np.array_equal(leg_bye_stage(p, 0.9, 0.5), p)
    q = leg_bye_stage(p, 0.9, 0.5, ("normal", "boundary_four"))
    assert int(np.argmax(q)) == 2 and abs(q.sum() - 1) < 1e-9
