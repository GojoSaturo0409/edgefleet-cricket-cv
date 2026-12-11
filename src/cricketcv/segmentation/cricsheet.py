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
