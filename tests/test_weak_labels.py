"""Tests for weak-label helpers: score-bug text parsing and Cricsheet alignment."""
import json

from cricketcv.segmentation import cricsheet as cs
from cricketcv.segmentation.scorebug import parse_scorebug_text


def test_parse_scorebug_variants():
    s = parse_scorebug_text("ENG 19-0 P 2.3")
    assert (s.runs, s.wkts, s.balls) == (19, 0, 15)
    s = parse_scorebug_text("145/3 OVERS 17.4")
    assert (s.runs, s.wkts, s.balls) == (145, 3, 106)
    s = parse_scorebug_text("IND 88-2")
    assert (s.runs, s.wkts, s.balls) == (88, 2, None)
    assert parse_scorebug_text("no digits here") is None
    assert parse_scorebug_text("12-15") is None  # 15 wickets is impossible


def _match(tmp_path):
    d = lambda b, e=None, w=None: {"batter": "a", "bowler": "b", "non_striker": "c",  # noqa: E731
                                   "runs": {"batter": b, "extras": sum((e or {}).values()),
                                            "total": b + sum((e or {}).values())},
                                   **({"extras": e} if e else {}), **({"wickets": w} if w else {})}
    j = {"info": {"teams": ["A", "B"], "dates": ["2024-01-01"], "gender": "male"},
         "innings": [{"team": "A", "overs": [{"over": 0, "deliveries": [
             d(0), d(0, {"wides": 1}), d(4), d(0, {"legbyes": 1}), d(6), d(1), d(0, None, [{"kind": "bowled"}])]}]}]}
    p = tmp_path / "1.json"
    p.write_text(json.dumps(j))
    return p


def test_cricsheet_labels_and_prestate(tmp_path):
    _, dels = cs.load_match(_match(tmp_path))
    assert [x.label for x in dels] == ["normal", "wide", "boundary_four", "leg_bye", "boundary_six", "normal",
                                       "wicket"]
    # wide does not consume a legal ball; leg bye does
    assert [(x.pre_runs, x.pre_balls) for x in dels] == [(0, 0), (0, 1), (1, 1), (5, 2), (6, 3), (12, 4), (13, 5)]


def test_align_with_missing_ocr(tmp_path):
    _, dels = cs.load_match(_match(tmp_path))
    states = [(0, 0, 0), None, (1, 0, 1), (5, 0, 2), None, (12, 0, 4), (13, 0, 5)]
    assert cs.align(states, dels) == [0, 1, 2, 3, 4, 5, 6]
    # highlights: only some deliveries shown -> anchors only
    assert cs.align([(1, 0, 1), (6, 0, 3)], dels) == [2, 4]
