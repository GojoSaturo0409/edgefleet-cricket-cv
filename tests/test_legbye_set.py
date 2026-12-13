import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from eval_legbye_set import find_window, wilson  # noqa: E402


def test_window_is_the_one_whose_fpv_part_holds_the_time():
    w = [(0, 10.0, 16.0), (1, 40.0, 47.0)]
    assert find_window(w, 41.0) == 1
    assert find_window(w, 38.0) == 1      # marked a little early
    assert find_window(w, 15.5) == 0
    assert find_window(w, 25.0) is None


def test_wilson_range():
    lo, hi = wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert wilson(0, 0) == [0.0, 1.0]
