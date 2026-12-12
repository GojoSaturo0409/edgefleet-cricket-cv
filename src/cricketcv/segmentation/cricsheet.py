"""Cricsheet ball-by-ball data -> per-delivery labels, and alignment of delivery windows to Cricsheet deliveries.

Each Cricsheet delivery has runs.batter, runs.extras, runs.total, extras{wides,legbyes,byes,noballs,penalty} and
wickets. We derive the label:
    wides -> wide;  legbyes -> leg_bye;  batter runs 4/6 (non-extras) -> boundary_four/six;  wicket -> wicket;
    noballs -> no_ball;  otherwise -> normal.
and the score state BEFORE the delivery (runs, wkts, legal balls). A window whose score bug (read just before the
ball) shows state S is aligned to the delivery whose pre-state is S. Several deliveries share a pre-state only in
pathological cases (consecutive dot wides cannot: a wide adds >= 1 run). Unreadable OCR is filled in by a
monotone DP over the window sequence.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class CSDelivery:
    innings: int
    over: int
    ball_in_over: int        # 1-based index within the over (including extras)
    pre_runs: int
    pre_wkts: int
    pre_balls: int           # legal balls before this delivery
    label: str
    batter_runs: int
    total_runs: int
    batting_team: str


def label_of(d: dict) -> str:
    ex = d.get("extras", {}) or {}
    if "wides" in ex:
        return "wide"
    if "noballs" in ex:
        return "no_ball"
    if d.get("wickets"):
        return "wicket"
    if "legbyes" in ex:
        return "leg_bye"
    br = d["runs"]["batter"]
    if br == 6 and not d["runs"].get("non_boundary"):
        return "boundary_six"
    if br == 4 and not d["runs"].get("non_boundary"):
        return "boundary_four"
    return "normal"


def load_match(path: str | Path) -> tuple[dict, list[CSDelivery]]:
    j = json.loads(Path(path).read_text())
    out = []
    for ii, inn in enumerate(j["innings"]):
        if inn.get("super_over"):
            continue
        runs = wkts = balls = 0
        for ov in inn["overs"]:
            for bi, d in enumerate(ov["deliveries"]):
                lab = label_of(d)
                out.append(CSDelivery(ii, ov["over"], bi + 1, runs, wkts, balls, lab, d["runs"]["batter"],
                                      d["runs"]["total"], inn["team"]))
                runs += d["runs"]["total"]
                wkts += len(d.get("wickets", []))
                ex = d.get("extras", {}) or {}
                if "wides" not in ex and "noballs" not in ex:
                    balls += 1
    return j["info"], out


def find_match(cricsheet_dir: str | Path, teams: set[str], date: str | None = None, gender: str | None = None
               ) -> list[tuple[str, dict]]:
    """Search Cricsheet JSON files for matches between `teams` (substring match) on `date` (YYYY-MM-DD)."""
    hits = []
    for p in Path(cricsheet_dir).rglob("*.json"):
        try:
            info = json.loads(p.read_text())["info"]
        except Exception:
            continue
        ts = {t.lower() for t in info.get("teams", [])}
        if not all(any(q.lower() in t for t in ts) for q in teams):
            continue
        if gender and info.get("gender") != gender:
            continue
        if date and date not in info.get("dates", []):
            continue
        hits.append((str(p), info))
    return hits


def align(window_states: list[tuple[int, int, int | None] | None], deliveries: list[CSDelivery]
          ) -> list[int | None]:
    """Map each window (pre-delivery OCR state (runs, wkts, balls) or None) to an index into `deliveries`.

    Exact state matches anchor the alignment (innings inferred from the matches); windows between anchors are
    filled monotonically if the number of windows equals the number of deliveries in the gap, else left None.
    """
    index: dict[tuple, list[int]] = {}
    for i, d in enumerate(deliveries):
        index.setdefault((d.pre_runs, d.pre_wkts, d.pre_balls), []).append(i)
        index.setdefault((d.pre_runs, d.pre_wkts, None), []).append(i)
    res: list[int | None] = [None] * len(window_states)
    last = -1
    for w, st in enumerate(window_states):
        if st is None:
            continue
        cands = [c for c in index.get(tuple(st), []) if c > last]
        if cands:
            res[w] = cands[0]
            last = cands[0]
    # fill gaps of equal length between anchors
    anchors = [(w, d) for w, d in enumerate(res) if d is not None]
    for (w0, d0), (w1, d1) in zip(anchors, anchors[1:]):
        if w1 - w0 == d1 - d0 and w1 - w0 > 1:
            for k in range(1, w1 - w0):
                res[w0 + k] = d0 + k
    return res


# Number pairs such as 145-3, 3/145 (some broadcasters print wickets first) and overs such as 12.4
_PAIR = re.compile(r"(?<![\d.])(\d{1,3})\s*[-/]\s*(\d{1,3})(?![\d.])")
_OVER = re.compile(r"(?<![\d/.])(\d{1,2})\.([0-5])(?!\d)")
MIN_ALIGNED = 0.3   # share of windows with an exact score match; correct matches reach 0.55-0.98, wrong ones <= 0.19


def align_text(raws: list[str], deliveries: list[CSDelivery]) -> tuple[list[int | None], float]:
    """Align windows to deliveries from the raw score-bug text. Returns (delivery index per window, share of windows
    whose text shows the exact runs-wickets before that delivery).

    All numbers in the text are kept as evidence instead of guessing which one is the score, and the best monotone path
    through the whole match is found by dynamic programming, so one misread cannot throw off everything after it.
    """
    ev = []
    for r in raws:
        t = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", r or "")
        p = {(int(a), int(b)) for a, b in _PAIR.findall(t)}
        ev.append((p | {(b, a) for a, b in p}, {int(a) * 6 + int(b) for a, b in _OVER.findall(t)}))

    def score(e, d) -> float:
        return 2.0 * ((d.pre_runs, d.pre_wkts) in e[0]) + 1.5 * (d.pre_balls % 6 != 0 and d.pre_balls in e[1])

    n, m = len(raws), len(deliveries)
    S = [[0.0] * (m + 1) for _ in range(n + 1)]
    B = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        e = ev[i - 1]
        miss = -0.5 if e[0] or e[1] else 0.05   # unreadable windows may sit anywhere
        for j in range(1, m + 1):
            s = score(e, deliveries[j - 1])
            S[i][j], B[i][j] = max((S[i - 1][j - 1] + (s if s >= 2 else miss), 1), (S[i - 1][j], 2), (S[i][j - 1], 3))
    res: list[int | None] = [None] * n
    i, j = n, m
    while i and j:
        if B[i][j] == 1:
            if score(ev[i - 1], deliveries[j - 1]) >= 2:
                res[i - 1] = j - 1
            i, j = i - 1, j - 1
        elif B[i][j] == 2:
            i -= 1
        else:
            j -= 1
    anchors = [(w, d) for w, d in enumerate(res) if d is not None]
    for (w0, d0), (w1, d1) in zip(anchors, anchors[1:]):   # short gaps with as many windows as deliveries
        if 1 < w1 - w0 == d1 - d0 <= 4:
            for k in range(1, w1 - w0):
                res[w0 + k] = d0 + k
    return res, len(anchors) / max(n, 1)
