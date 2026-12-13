#!/usr/bin/env python
"""Pick and cut the demo videos (samples/videos/demo_*.mp4) from TEST-split inference runs.

For each scenario (wide, leg_bye, boundary_four, boundary_six) choose the delivery that is (1) from a test match,
(2) correctly predicted according to the person-checked label (data/labels/verified/*.csv), else the Cricsheet scorecard,
(3) highest outcome_conf. Cut [start - pre, end + post] (+ the banner) from output.mp4, re-encode to 720p-ish
H.264 under the size cap. Also cut demo_full_over.mp4: the longest run of >= 6 consecutive deliveries.
With --legbye-run, the leg-bye demo comes from a run on a clip of the separate leg-bye test (split legbye_test, also never trained on),
so that the umpire's signal can be shown: the best correct call in the main test matches does not show it.
Writes samples/videos/demos.json describing every pick (match, times, predicted vs verified label) for the README.

python scripts/make_demos.py --runs $RUNS/infer_test/<tag> [--pre 2 --post 4 --max-mb 24]
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCEN = {"wide": "demo_wide", "leg_bye": "demo_legbye", "boundary_four": "demo_four", "boundary_six": "demo_six"}


def verified() -> dict:
    v = {}
    for f in (ROOT / "data/labels/verified").glob("*.csv"):
        for r in csv.DictReader(open(f)):
            v[(r["match_id"], int(r["start_frame"]))] = r["verified_label"]
    return v


def scorecard(d: Path | None) -> dict:
    """Cricsheet labels of the windows ($DATA/weak_labels/<match>.csv), for picks nobody reviewed."""
    v = {}
    for f in d.glob("*.csv") if d else ():
        for r in csv.DictReader(open(f)):
            if r["cricsheet_label"]:
                v[(r["match_id"], int(r["start_frame"]))] = r["cricsheet_label"]
    return v


def cut(src: Path, dst: Path, s: float, e: float, max_mb: float) -> float:
    dur = e - s
    kbps = int(max_mb * 8192 * 0.92 / dur) - 96  # video bitrate budget after 96 kb/s audio
    vf = "scale='min(1280,iw)':-2"
    cmd = ["ffmpeg", "-v", "error", "-y", "-ss", f"{s:.2f}", "-i", str(src), "-t", f"{dur:.2f}", "-vf", vf,
           "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-maxrate", f"{max(kbps, 300)}k",
           "-bufsize", f"{2 * max(kbps, 300)}k", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)
    return dst.stat().st_size / 2**20


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True, help="dir with <match>/{events.json,output.mp4}")
    ap.add_argument("--out", type=Path, default=ROOT / "samples/videos")
    ap.add_argument("--weak-labels", type=Path)
    ap.add_argument("--legbye-run", type=Path, help="run folder named after its match, made with infer.py --start --duration")
    ap.add_argument("--legbye-offset", type=float, default=0.0, help="the --start of that run")
    ap.add_argument("--pre", type=float, default=2.0)
    ap.add_argument("--post", type=float, default=4.0)
    ap.add_argument("--max-mb", type=float, default=24.0)
    a = ap.parse_args()
    split = {r["match_id"]: r["split"] for r in csv.DictReader(open(ROOT / "data/sources.csv"))}
    ver, card = verified(), scorecard(a.weak_labels)
    cands = {k: [] for k in SCEN}
    runs = {}
    for ev_p in sorted(a.runs.glob("*/events.json")):
        m = ev_p.parent.name
        if split.get(m) != "test" or not (ev_p.parent / "output.mp4").exists():
            continue
        ev = json.loads(ev_p.read_text())
        runs[m] = ev
        for d in ev["deliveries"]:
            k = (m, d["start_frame"])
            truth = ver.get(k) or card.get(k)
            if d["outcome"] in cands and (truth is None or truth == d["outcome"]):
                # person-checked picks rank above scorecard-checked ones, and those above unchecked ones
                cands[d["outcome"]].append((2 if k in ver else int(k in card), d["outcome_conf"], m, d))
    a.out.mkdir(parents=True, exist_ok=True)
    picks = {}
    for oc, lst in cands.items():
        if not lst:
            print(f"no candidate for {oc}")
            continue
        is_ver, conf, m, d = max(lst, key=lambda x: (x[0], x[1]))
        banner = runs[m]["config"]["render"]["banner_seconds"]
        s, e = max(0.0, d["start_s"] - a.pre), d["end_s"] + max(a.post, banner)
        mb = cut(a.runs / m / "output.mp4", a.out / f"{SCEN[oc]}.mp4", s, e, a.max_mb)
        picks[SCEN[oc]] = {"match": m, "split": "test", "delivery_id": d["delivery_id"], "start_s": round(s, 2),
                           "end_s": round(e, 2), "predicted": oc, "conf": conf,
                           "verified_label": ver.get((m, d["start_frame"])), "scorecard_label": card.get((m, d["start_frame"])), "size_mb": round(mb, 1)}
        print(SCEN[oc], picks[SCEN[oc]])
    if a.legbye_run:
        ev, m = json.loads((a.legbye_run / "events.json").read_text()), a.legbye_run.name
        d = next(x for x in ev["deliveries"] if x["outcome"] == "leg_bye")
        assert split[m] == "legbye_test"
        s, e = max(0.0, d["start_s"] - a.pre), d["end_s"] + 2.0
        mb = cut(a.legbye_run / "output.mp4", a.out / "demo_legbye.mp4", s, e, a.max_mb)
        picks["demo_legbye"] = {"match": m, "split": "legbye_test", "delivery_id": d["delivery_id"], "start_s": round(s, 2), "end_s": round(e, 2),
                                "run_starts_at_s": a.legbye_offset, "predicted": "leg_bye", "conf": d["outcome_conf"], "verified_label": None,
                                "scorecard_label": "leg_bye", "size_mb": round(mb, 1)}
        print("demo_legbye", picks["demo_legbye"])
    # Full over: longest run of consecutive windows (gap < 60 s) in any test match, first 6 deliveries of it.
    best = None
    for m, ev in runs.items():
        ds, run = ev["deliveries"], []
        for d in ds:
            if run and d["start_s"] - run[-1]["end_s"] > 60:
                run = []
            run.append(d)
            if len(run) >= 6 and (best is None or len(run) > len(best[1])):
                best = (m, list(run))
    if best:
        m, run = best
        run = run[:6]
        s, e = max(0.0, run[0]["start_s"] - a.pre), run[-1]["end_s"] + a.post
        mb = cut(a.runs / m / "output.mp4", a.out / "demo_full_over.mp4", s, e, a.max_mb)
        picks["demo_full_over"] = {"match": m, "split": "test", "start_s": round(s, 2), "end_s": round(e, 2),
                                   "deliveries": [[d["delivery_id"], d["outcome"], d["outcome_conf"]] for d in run],
                                   "size_mb": round(mb, 1)}
    (a.out / "demos.json").write_text(json.dumps(picks, indent=2))


if __name__ == "__main__":
    main()
