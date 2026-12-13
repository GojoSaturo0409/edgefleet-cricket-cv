#!/usr/bin/env python
"""Gather every metric that exists in eval/ into eval/RESULTS.md, plus pipeline speed -> eval/runtime.json.

Missing metrics are listed as pending, never filled in. python scripts/collect_results.py --data $DATA --runs $RUNS
"""
import argparse
import csv
import json
from pathlib import Path

EV = Path(__file__).resolve().parents[1] / "eval"


def js(name):
    p = EV / name
    return json.loads(p.read_text()) if p.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, required=True)
    a = ap.parse_args()
    EV.mkdir(exist_ok=True)
    L, pending = ["# Results on the test matches", ""], []
    if m := js("activity_metrics.json"):
        t = m["three_class"]
        L += [f"**Delivery outcome** ({m['model']}, {m['n']} deliveries, labels: {m['test_labels']})", "",
              f"- 5 classes: macro-F1 {m['macro_f1']:.3f}, accuracy {m['accuracy']:.3f}, ECE {m['ece']:.3f}",
              f"- 3 classes + normal: macro-F1 {t['macro_f1']:.3f}, accuracy {t['accuracy']:.3f}", "",
              "| class | precision | recall | F1 | deliveries |", "|---|---|---|---|---|"]
        L += [f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1']:.3f} | {v['support']} |"
              for k, v in m["per_class"].items()] + [""]
    else:
        pending.append("delivery outcome")
    for title, f in (("Outcome ablation", "activity_ablation.csv"), ("Role ablation", "role_ablation.csv")):
        if (EV / f).exists():
            R = list(csv.DictReader(open(EV / f)))
            L += [f"**{title}**", "", "| " + " | ".join(R[0]) + " |", "|" + "---|" * len(R[0])]
            L += ["| " + " | ".join(r.values()) + " |" for r in R] + [""]
        else:
            pending.append(title.lower())
    if m := js("segmentation_metrics.json"):
        g, r = m["gt_marks"], m["review_precision"]
        L += [f"**Delivery detection**: recall {g['recall']:.3f}, precision {g['precision']:.3f} on {g.get('gt', 0)} "
              f"person-marked deliveries; {r['precision']:.3f} of {r['reviewed']} reviewed windows were real deliveries", ""]
    else:
        pending.append("delivery detection")
    if m := js("detection_metrics.json"):
        L += [f"**Role detector** ({m['images']} person-reviewed images, model pre-corrected): mAP@50 {m['map50']:.3f}, "
              f"mAP@50-95 {m['map50_95']:.3f}", ""]
    else:
        pending.append("role detector")
    if m := js("tracking_metrics.json"):
        L += [f"**Tracking, {k} detector**: " + ", ".join(
            f"{x} {y:.3f}" if isinstance(y, float) else f"{x} {y}" for x, y in v["overall"].items()) + ""
            for k, v in m.items()] + [""]
    else:
        pending.append("tracking")
    run = {}
    for p in sorted((a.runs / "infer_test/final").glob("*/events.json")):
        e = json.loads(p.read_text())
        r = e["runtime"]
        sec = e["n_frames"] / e["fps"]
        tot = r["pass1_s"] + r["pass2_s"] + r.get("outcomes_s", 0) + r["pass3_s"]
        run[p.parent.name] = {"video_min": round(sec / 60, 1), "segmentation_fps": round(e["n_frames"] / r["pass1_s"], 1),
                              "analysis_fps": round(r["analysis_fps"], 1), "export_fps": round(e["n_frames"] / r["pass3_s"], 1),
                              "total_min": round(tot / 60, 1), "x_realtime": round(sec / tot, 2)}
    if run:
        (EV / "runtime.json").write_text(json.dumps(run, indent=2))
        L += ["**Speed (RTX 2080 Ti)**: " + ", ".join(f"{k} {v['x_realtime']}x real time" for k, v in run.items()), ""]
    else:
        pending.append("speed")
    if pending:
        L += ["**Pending:** " + ", ".join(pending), ""]
    (EV / "RESULTS.md").write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
