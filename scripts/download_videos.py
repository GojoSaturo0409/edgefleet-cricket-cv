#!/usr/bin/env python
"""Download the broadcast videos listed in data/sources.csv with yt-dlp.

Raw footage is never committed: only the URL list and our labels are in git.
Prefers H.264 (avc1) <=720p because decord/OpenCV decode it reliably and quickly.

Examples
--------
python scripts/download_videos.py --out $DATA/raw                    # everything
python scripts/download_videos.py --out $DATA/raw --split test       # one split
python scripts/download_videos.py --out $DATA/raw --index $SLURM_ARRAY_TASK_ID   # one row (job array)
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

FORMAT = (
    "bv*[height<=720][vcodec^=avc1]+ba[ext=m4a]/"
    "bv*[height<=720][vcodec^=avc1]+ba/"
    "bv*[height<=720]+ba/b[height<=720]/b"
)


def read_sources(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,r_frame_rate,nb_frames:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    j = json.loads(out.stdout)
    s = j["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    return {"codec": s["codec_name"], "width": s["width"], "height": s["height"],
            "fps": num / den, "duration_s": float(j["format"]["duration"])}


def download(row: dict, out_dir: Path, js_runtime: str, sections: str | None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{row['match_id']}.mp4"
    if dst.exists() and dst.stat().st_size > 1_000_000:
        print(f"[skip] {dst} exists")
        return dst
    cmd = [sys.executable, "-m", "yt_dlp", "--no-playlist", "-f", FORMAT, "--merge-output-format", "mp4",
           "-o", str(out_dir / f"{row['match_id']}.%(ext)s"), "--retries", "10", "--fragment-retries", "10",
           "--concurrent-fragments", "4", "--no-progress"]
    if js_runtime and shutil.which(js_runtime):
        cmd += ["--js-runtimes", js_runtime]
    if sections:
        cmd += ["--download-sections", sections]
    cmd.append(row["url"])
    print("[run]", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    meta = probe(dst) | {k: row[k] for k in ("match_id", "youtube_id", "url", "split")}
    dst.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print("[done]", meta, flush=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sources", type=Path, default=Path("data/sources.csv"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "val", "test"])
    ap.add_argument("--match", help="only this match_id")
    ap.add_argument("--index", type=int, help="0-based row index (for SLURM job arrays)")
    ap.add_argument("--sections", help='yt-dlp --download-sections, e.g. "*0-600" for a 10-min smoke test')
    ap.add_argument("--js-runtime", default="node")
    a = ap.parse_args()

    rows = read_sources(a.sources)
    if a.split:
        rows = [r for r in rows if r["split"] == a.split]
    if a.match:
        rows = [r for r in rows if r["match_id"] == a.match]
    if a.index is not None:
        rows = [rows[a.index]] if a.index < len(rows) else []
    failed = []
    for r in rows:
        try:
            download(r, a.out, a.js_runtime, a.sections)
        except Exception as e:  # keep going; report at the end
            print(f"[fail] {r['match_id']}: {e}", flush=True)
            failed.append(r["match_id"])
    if failed:
        sys.exit(f"failed: {failed}")


if __name__ == "__main__":
    main()
