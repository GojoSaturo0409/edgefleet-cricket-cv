"""Turn shots (with view labels) into delivery windows.

A delivery window starts at an FPV shot (the bowler running in) and covers the follow-up shots (ball to the rope,
umpire signal) until the next FPV shot or `window_max_seconds`, whichever comes first.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

from cricketcv.segmentation.shots import Shot


@dataclass
class Window:
    delivery_id: int
    start: int
    end: int            # exclusive
    fpv_shot_id: int
    fpv_end: int        # end of the FPV shot itself (release + first moments)

    def to_dict(self) -> dict:
        return asdict(self)


def add_fpv_starts(cuts: list[int], views: dict[int, tuple[str, float]], n: int, stride: int, fps: float,
                   min_run_s: float = 1.2) -> list[int]:
    """Add a cut where a sustained FPV run begins in the middle of a shot: a missed cut or a dissolve would
    otherwise hide that delivery inside a longer shot of another view."""
    idx = sorted(views)
    need = max(2, int(round(min_run_s * fps / stride)))
    out, run = list(cuts), 0
    for k, i in enumerate(idx):
        if views[i][0] != "fpv":
            run = 0
            continue
        run += 1
        if run == need:
            start = idx[k - need + 1]
            prev = max((c for c in [0, *cuts] if c <= start + stride), default=0)
            before = [views[j][0] for j in idx[max(0, k - 2 * need + 1):k - need + 1] if j >= prev]
            if len(before) >= need // 2 and before.count("fpv") <= 0.3 * len(before):
                out.append(start)
    return sorted(set(out))


def label_shot(s: Shot, views: dict[int, tuple[str, float]], fps: float, head_s: float = 2.0) -> None:
    """Majority view, except that a shot which OPENS on the wide bowler's-end view is `fpv` even if the camera
    then zooms in on the batter or follows the ball. A shot that is tight from its first frame is a replay."""
    v = [views[i][0] for i in range(s.start, s.end) if i in views]
    if not v:
        return
    head = [views[i][0] for i in range(s.start, min(s.end, s.start + int(head_s * fps))) if i in views]
    if head and head.count("fpv") >= 0.5 * len(head):
        s.view, s.view_conf = "fpv", head.count("fpv") / len(head)
        return
    s.view, c = Counter(v).most_common(1)[0]
    s.view_conf = c / len(v)


def delivery_windows(shots: list[Shot], fps: float, min_fpv_s: float, max_window_s: float,
                     min_gap_s: float = 0.0, max_fpv_s: float = 8.0) -> list[Window]:
    fpv = [s for s in shots if s.view == "fpv" and (s.end - s.start) >= min_fpv_s * fps]
    wins: list[Window] = []
    last_start = -10**9
    for i, s in enumerate(fpv):
        if s.start - last_start < min_gap_s * fps:
            continue
        nxt = fpv[i + 1].start if i + 1 < len(fpv) else shots[-1].end
        end = min(nxt, s.start + int(round(max_window_s * fps)), shots[-1].end)
        # A missed cut can make the FPV shot arbitrarily long (rain break: 91 s), so both ends are capped.
        fpv_end = min(s.end, s.start + int(round(max_fpv_s * fps)), end)
        wins.append(Window(len(wins), s.start, end, s.shot_id, fpv_end))
        last_start = s.start
    return wins


def smooth_views(shots: list[Shot]) -> list[Shot]:
    """Very short shots between two shots of the same view are usually flashes/wipes: give them that view."""
    for i in range(1, len(shots) - 1):
        a, b, c = shots[i - 1], shots[i], shots[i + 1]
        if (b.end - b.start) < 6 and a.view == c.view:
            b.view = a.view
    return shots
