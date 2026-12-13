"""Round 2 is promoted only if macro-F1 rises and no strong class drops."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("sklearn")
O = ["normal", "wide", "leg_bye", "boundary_four", "boundary_six"]
ROOT = Path(__file__).resolve().parents[1]
TRUTH = [o for o in O for _ in range(20)]


def _write(d, preds):
    for s in range(3):
        (d / f"seed{s}").mkdir(parents=True)
        with open(d / f"seed{s}" / "pred_val.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["match_id", "delivery_id", *[f"p_{o}" for o in O]])
            for i, p in enumerate(preds):
                w.writerow(["m", i, *[float(o == p) for o in O]])


def _run(tmp, old, new):
    with open(tmp / "labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["match_id", "delivery_id", "split", "label"])
        w.writerows(["m", i, "val", o] for i, o in enumerate(TRUTH))
    _write(tmp / "video" / "main", old)
    _write(tmp / "video" / "r2", new)
    subprocess.run([sys.executable, str(ROOT / "scripts/promote_round.py"), "--runs", str(tmp), "--labels", str(tmp / "labels.csv")], check=True)
    return json.loads((tmp / "promotion.json").read_text())["video"]


def test_better_everywhere_is_promoted(tmp_path):
    assert _run(tmp_path, ["normal" if o == "leg_bye" else o for o in TRUTH], TRUTH)["promoted"]


def test_drop_in_strong_class_blocks(tmp_path):
    old = ["normal" if o == "leg_bye" else o for o in TRUTH]
    new = list(TRUTH)
    new[20:28] = ["leg_bye"] * 8  # wides lost, while macro-F1 still rises
    r = _run(tmp_path, old, new)
    assert sum(r["r2"]) > sum(r["main"]) and not r["promoted"] and "wide" in r["dropped_too_much"]


def test_tie_keeps_current_round(tmp_path):
    r = _run(tmp_path, [*TRUTH[:-1], "normal"], TRUTH)  # one clip better
    assert sum(r["r2"]) > sum(r["main"]) and not r["promoted"] and not r["dropped_too_much"]
