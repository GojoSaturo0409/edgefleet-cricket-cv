# DEVLOG

Running log of what was tried, what failed, and the numbers. The report's "improvements made during
development" section is built from this file.

## 2026-12-11 (Fri) — M0 setup
- Ada HPC: account `research`/QoS `medium` (4 GPUs max). Nodes gnode045+ are RTX 2080 Ti (11 GB, Turing):
  pinned torch 2.5.1+cu121, fp16 AMP (no bf16).
- `/share1` user quota is full (pre-existing data) -> all data on node-local `/scratch` of one pinned data node
  (gnode049); jobs pinned with `--nodelist` via `hpc/submit.sh`. Our QoS = 4 GPUs = 1 node, so no parallelism lost.
- Env build #1 picked up stale packages from `~/.local` (pip "Requirement already satisfied ... ~/.local").
  Fix: `PYTHONNOUSERSITE=1` everywhere.
- YouTube: yt-dlp 2024.04 fails ("Precondition check failed"); yt-dlp 2026.12 + node JS runtime works. Default
  stream is AV1 -> force H.264 (avc1) <=720p for reliable decoding with OpenCV/decord.
- FPV dataset (KumailAbb/FPVShotDetection) releases only (YouTube id, frame number) lists + VOC boxes;
  frames must be rebuilt from ~65 source videos (scripts/rebuild_fpv_dataset.py).
- 32 candidate videos from official channels (NZC, ECB, CWI, MLC, SA20, county, BBL, cricket.com.au);
  89 h total; split by match 21/5/6 (train/val/test).
