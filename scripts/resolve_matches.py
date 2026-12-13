#!/usr/bin/env python
"""Identify videos without a cricsheet_id from their on-screen scores -> data/resolved_ids.json + weak labels.

Every Cricsheet match with the same teams, format, gender and year (whatever the row states) is aligned to the video's
score-bug text. The best one is accepted only if >= cs.MIN_ALIGNED of the windows show its exact scores and it beats the
runner-up by 2x. A video of a match that is already in the project (any split) is rejected: the same match uploaded twice
could otherwise put a val or test match into training. Rejected videos get no labels, so nothing trains on them.

python scripts/resolve_matches.py --data $DATA --cricsheet $DATA/public/cricsheet
"""
import argparse
import csv
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cricketcv.segmentation import cricsheet as cs  # noqa: E402

FMT = {"ODI": {"ODI"}, "T20I": {"T20", "IT20"}, "T20": {"T20"}}


def candidates(row: dict, infos: dict) -> list[str]:
    desc = row["match_desc"]
    year = re.search(r"\b(20\d\d)\b", desc)
    teams = [t.strip() for t in re.sub(r"\b20\d\d\b.*|\bODI\b.*", "", desc).split(" v ")]
    out = []
    for cid, i in infos.items():
        if i.get("match_type") not in FMT[row["format"]] or (row["gender"] and i["gender"] != row["gender"]):
            continue
        if year and not any(str(d).startswith(year[1]) for d in i["dates"]):
            continue
        if all(any(t in x for x in i["teams"]) for t in teams):
            out.append(cid)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--cricsheet", type=Path, required=True)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(ROOT / "data/sources.csv")))
    todo = [r for r in rows if not r["cricsheet_id"]]
    taken = {r["cricsheet_id"]: r["match_id"] for r in rows if r["cricsheet_id"]}
    # matches kept for the separate leg-bye test must never be trained on
    taken |= {r["cricsheet_id"]: "the leg-bye test" for r in csv.DictReader(open(ROOT / "data/leg_bye_test_matches.csv"))}
    paths, infos = {}, {}
    for p in a.cricsheet.rglob("*.json"):
        try:
            infos[p.stem] = json.loads(p.read_text())["info"]
            paths[p.stem] = p
        except (KeyError, TypeError, ValueError):
            continue
    result = {}
    for r in todo:
        m = r["match_id"]
        f = a.data / "weak_labels" / f"{m}.csv"
        if not f.exists():
            result[m] = {"status": "no windows"}
            continue
        W = list(csv.DictReader(open(f)))
        raws = [w["ocr_raw"] for w in W]
        sc = []
        for cid in candidates(r, infos):
            dels = cs.load_match(paths[cid])[1]
            if dels:
                idx, share = cs.align_text(raws, dels)
                sc.append((share, cid, dels, idx))
        sc.sort(key=lambda x: -x[0])
        share, cid, dels, idx = sc[0] if sc else (0.0, None, [], [])
        second = sc[1][0] if len(sc) > 1 else 0.0
        status = "ok"
        if share < cs.MIN_ALIGNED or share < 2 * second:
            status = "not identified"
        elif cid in taken:
            status = f"duplicate of {taken[cid]}"
        else:
            taken[cid] = m
        good = status == "ok"
        for k, w in enumerate(W):
            d = dels[idx[k]] if good and idx[k] is not None else None
            w["cricsheet_label"] = w["weak_label"] = d.label if d else ""
            w["cricsheet_ref"] = f"{cid} inn{d.innings + 1} {d.over}.{d.ball_in_over}" if d else ""
        tmp = f.with_suffix(".tmp")
        with open(tmp, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(W[0]))
            wr.writeheader()
            wr.writerows(W)
        os.replace(tmp, f)
        result[m] = {"status": status, "cricsheet_id": cid, "share": round(share, 3), "runner_up": round(second, 3),
                     "candidates": len(sc), "info": {k: infos[cid].get(k) for k in ("teams", "dates", "venue")} if cid else None}
        print(m, result[m], flush=True)
    (a.data / "resolved_ids.json").write_text(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
