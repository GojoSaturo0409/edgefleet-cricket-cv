#!/usr/bin/env python
"""Find the Cricsheet id for each row of data/sources.csv (fills the empty `cricsheet_id` column).

Candidates: Cricsheet JSONs whose two teams appear in `match_desc` ("A v B ..."), same gender and format family,
and whose year matches a 4-digit year in match_desc (else upload year or the year before). Ranked by venue/city
words and the match number ("3rd T20I", "Final") found in match_desc. A unique top candidate is written back;
ambiguous rows are printed for a human decision (never guessed).

python scripts/match_cricsheet.py --cricsheet $DATA/public/cricsheet [--write]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FMT = {"T20I": {"T20"}, "T20": {"T20"}, "ODI": {"ODI"}, "Test": {"Test", "MDM"}, "ODIW": {"ODI"}}
ORD = {"1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "5th": 5}


def load_index(root: Path) -> list[dict]:
    cache = root / "_index.json"
    if cache.exists():
        return json.loads(cache.read_text())
    idx = []
    for p in root.rglob("*.json"):
        if p.name.startswith("_"):
            continue
        try:
            info = json.loads(p.read_text())["info"]
        except Exception:
            continue
        idx.append({"id": p.stem, "path": str(p.relative_to(root)), "teams": info.get("teams", []),
                    "gender": info.get("gender"), "match_type": info.get("match_type"),
                    "dates": info.get("dates", []), "venue": info.get("venue", ""), "city": info.get("city", ""),
                    "event": info.get("event", {})})
    cache.write_text(json.dumps(idx))
    return idx


def teams_of(desc: str) -> list[str]:
    m = re.match(r"(.+?)\s+v(?:s\.?)?\s+(.+?)(?:\s+(?:\d|1st|2nd|3rd|4th|5th|Final|Eliminator|Qualifier|T20|ODI|Test|"
                 r"Match|BBL|Big|Vitality|Blast)|,|$)", desc)
    if not m:
        return []
    clean = lambda t: re.sub(r"\b(Women|Men)\b", "", t).strip()  # noqa: E731
    return [clean(m.group(1)), clean(m.group(2))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cricsheet", type=Path, required=True)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--redo", action="store_true", help="recompute candidate lists")
    a = ap.parse_args()
    idx = load_index(a.cricsheet)
    rows = list(csv.DictReader(open(ROOT / "data/sources.csv")))
    for r in rows:
        r.setdefault("cricsheet_candidates", "")
    for r in rows:
        if r["cricsheet_id"] or (r["cricsheet_candidates"] and not a.redo):
            continue
        desc, teams = r["match_desc"], teams_of(r["match_desc"])
        years = re.findall(r"\b(20\d\d)\b", desc)
        explicit = bool(years)  # no year in the title: uploads can come years after the match -> any season
        num = next((v for k, v in ORD.items() if k in desc), None)
        words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", desc)}
        cands = []
        for c in idx:
            if not teams or not all(any(t.lower() in x.lower() or x.lower() in t.lower() for x in c["teams"])
                                    for t in teams):
                continue
            if c["gender"] != r["gender"] or (explicit and not any(d[:4] in years for d in c["dates"])):
                continue
            if c["match_type"] not in FMT.get(r["format"], {c["match_type"]}):
                continue
            score = sum(w in (c["venue"] + " " + c["city"]).lower() for w in words)
            mn = c["event"].get("match_number")
            if num and mn == num:
                score += 2
            if "final" in desc.lower() and "final" in str(c["event"].get("stage", "")).lower() + \
                    str(c["event"].get("match_number", "")).lower():
                score += 2
            cands.append((score, c))
        cands.sort(key=lambda x: -x[0])
        top = [c for s, c in cands if s == cands[0][0]] if cands else []
        status = "OK" if len(top) == 1 and cands[0][0] >= 2 else ("NONE" if not top else "AMBIG")
        if status == "OK":
            r["cricsheet_id"] = top[0]["id"]
        else:  # resolved later from the OCR score sequence (autolabel_events.py picks the best-aligning one)
            r["cricsheet_candidates"] = ";".join(c["id"] for _, c in cands[:8 if explicit else 40])
        print(f"{status:5s} {r['match_id']:24s} teams={teams} years={years} ->",
              [(s, c["id"], c["dates"][:1], c["venue"][:30], c["event"].get("match_number")) for s, c in cands[:4]])
    if a.write:
        with open(ROOT / "data/sources.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
