"""Exporters: frames.jsonl, frames.csv, events.json (+ JSON-Schema validation)."""
from __future__ import annotations

import csv
import json
from importlib import resources
from pathlib import Path
from typing import Any

CSV_FIELDS = ["frame", "time_s", "shot_id", "view", "delivery_id", "track_id", "role", "role_conf", "det_conf",
              "x1", "y1", "x2", "y2"]


def load_schema(name: str) -> dict:
    return json.loads(resources.files("cricketcv.io").joinpath("schemas", f"{name}.schema.json").read_text())


class FrameWriter:
    """Streams one JSON object per frame to frames.jsonl and one CSV row per detection to frames.csv."""

    def __init__(self, out_dir: str | Path):
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl = open(out_dir / "frames.jsonl", "w")
        self.csv_f = open(out_dir / "frames.csv", "w", newline="")
        self.csv = csv.writer(self.csv_f)
        self.csv.writerow(CSV_FIELDS)

    def write(self, rec: dict[str, Any]) -> None:
        self.jsonl.write(json.dumps(rec, separators=(",", ":")) + "\n")
        for p in rec["persons"]:
            x1, y1, x2, y2 = p["bbox_xyxy"]
            self.csv.writerow([rec["frame"], rec["time_s"], rec["shot_id"], rec["view"],
                               "" if rec["delivery_id"] is None else rec["delivery_id"], p["track_id"], p["role"],
                               p["role_conf"], p["det_conf"], x1, y1, x2, y2])

    def close(self) -> None:
        self.jsonl.close()
        self.csv_f.close()


def write_events(path: str | Path, events: dict) -> None:
    Path(path).write_text(json.dumps(events, indent=2))


def validate_frame(rec: dict) -> None:
    import jsonschema

    jsonschema.validate(rec, load_schema("frame"))


def validate_events(ev: dict) -> None:
    import jsonschema

    jsonschema.validate(ev, load_schema("events"))
