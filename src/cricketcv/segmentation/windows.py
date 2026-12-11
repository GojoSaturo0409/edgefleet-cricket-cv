"""Turn shots (with view labels) into delivery windows.

A delivery window starts at an FPV shot (the bowler running in) and covers the follow-up shots (ball to the rope,
umpire signal) until the next FPV shot or `window_max_seconds`, whichever comes first.
"""
from __future__ import annotations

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


def delivery_windows(shots: list[Shot], fps: float, min_fpv_s: float, max_window_s: float,
                     min_gap_s: float = 0.0) -> list[Window]:
    fpv = [s for s in shots if s.view == "fpv" and (s.end - s.start) >= min_fpv_s * fps]
    wins: list[Window] = []
    last_start = -10**9
    for i, s in enumerate(fpv):
        if s.start - last_start < min_gap_s * fps:
            continue
        nxt = fpv[i + 1].start if i + 1 < len(fpv) else shots[-1].end
        end = min(nxt, s.start + int(round(max_window_s * fps)), shots[-1].end)
        end = max(end, s.end)  # never cut the FPV shot itself
        wins.append(Window(len(wins), s.start, end, s.shot_id, s.end))
        last_start = s.start
    return wins


def smooth_views(shots: list[Shot]) -> list[Shot]:
    """Very short shots between two shots of the same view are usually flashes/wipes: give them that view."""
    for i in range(1, len(shots) - 1):
        a, b, c = shots[i - 1], shots[i], shots[i + 1]
        if (b.end - b.start) < 6 and a.view == c.view:
            b.view = a.view
    return shots
