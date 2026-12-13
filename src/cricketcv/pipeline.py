"""End-to-end orchestration: video -> shots/views -> delivery windows -> detection+tracking+roles -> umpire
signal (+ video model) -> outcome -> annotated MP4, frames.jsonl/csv, events.json.

Three passes over the video:
  1. downscaled decode (ffmpeg) for shot boundaries + view labels  -> delivery windows
  2. full-res decode of the frames in scope: detection, tracking, pitch geometry, umpire pose
  3. re-decode + render overlays and write the per-frame exports
"""
from __future__ import annotations

import gc
import hashlib
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from cricketcv import OUTCOMES, ROLES
from cricketcv.activity.outcome import combine, gesture_to_outcome_probs, leg_bye_stage
from cricketcv.activity.pose_rules import GESTURES, classify_sequence, normalise
from cricketcv.io.video import FFmpegWriter, FrameReader, iter_small_frames, join_videos, probe
from cricketcv.io.writers import FrameWriter, write_events
from cricketcv.roles.assign import refine_shot
from cricketcv.roles.geometry import geometry_prior
from cricketcv.roles.pitch import Pitch, find_pitch
from cricketcv.segmentation.shots import boundaries_from_hists, frame_hist, shots_from_cuts
from cricketcv.segmentation.views import build_view_classifier
from cricketcv.segmentation.windows import add_fpv_starts, delivery_windows, label_shot, smooth_views


def _log(msg: str) -> None:
    print(f"[cricketcv {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------------------------- pass 1
def segment(video: str, cfg, info) -> tuple[list, list, dict]:
    sc = cfg.segmentation
    vc = build_view_classifier(cfg)
    hists, views, buf = [], {}, []

    def flush_views():
        if buf:
            views.update(zip([i for i, _ in buf], vc.predict_batch([f for _, f in buf])))
            buf.clear()
    t0 = time.time()
    for i, small in enumerate(tqdm(iter_small_frames(video, sc.analysis_width, sc.analysis_height),
                                   total=info.n_frames, desc="pass1 segment", mininterval=10)):
        hists.append(frame_hist(small))
        if i % sc.view_stride == 0:
            buf.append((i, small))
            if len(buf) == 64:
                flush_views()
    flush_views()
    n = len(hists)
    cuts = boundaries_from_hists(np.stack(hists), sc.hist_threshold, sc.min_shot_frames)
    cuts = add_fpv_starts(cuts, views, n, sc.view_stride, info.fps)
    shots = shots_from_cuts(cuts, n)
    for s in shots:
        label_shot(s, views, info.fps)
    shots = smooth_views(shots)
    wins = delivery_windows(shots, info.fps, sc.min_fpv_seconds, sc.window_max_seconds, sc.fpv_min_seconds_between)
    stats = {"pass1_s": time.time() - t0, "frames": n, "shots": len(shots), "deliveries": len(wins),
             "views": dict(Counter(s.view for s in shots))}
    _log(f"pass1: {stats}")
    return shots, wins, stats


# ----------------------------------------------------------------------------------------------- pass 2
class Analyzer:
    def __init__(self, cfg):
        from ultralytics import YOLO

        from cricketcv.detection.detector import PersonTracker, resolve_weights

        d, t, a = cfg.detection, cfg.tracking, cfg.activity
        self.cfg = cfg
        self.tracker = PersonTracker(d.weights, t.tracker_cfg, d.imgsz, d.conf, d.iou, d.half, cfg.device,
                                     d.role_classes)
        self.pose = YOLO(resolve_weights(a.pose_weights))
        self.new_shot()
        self.pose_kw = dict(imgsz=a.pose_imgsz, conf=0.3, device=cfg.device, half=cfg.device != "cpu",
                            verbose=False, classes=[0])

    def new_shot(self) -> None:
        self.pitch, self.last_pitch_i = None, -10**9

    def geo_probs(self, frame: np.ndarray, dets, view: str, i: int) -> np.ndarray:
        """(N, 5) geometry-prior role probabilities for the detections of frame i (pitch re-estimated every 10 f)."""
        cfg, H = self.cfg, frame.shape[0]
        if view == "fpv" and (cfg.roles.use_geometry or not cfg.detection.role_classes):
            if i - self.last_pitch_i >= 10:
                scale = 640 / frame.shape[1]
                p = find_pitch(cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
                if p is not None:
                    self.pitch = Pitch(p.top / scale, p.bottom / scale,
                                       np.array([p.cx_coef[0], p.cx_coef[1] / scale]),
                                       np.array([p.hw_coef[0], p.hw_coef[1] / scale]), p.area_frac, p.score)
                self.last_pitch_i = i
            if self.pitch is None and cfg.detection.role_classes:
                return np.full((len(dets.xyxy), len(ROLES)), 1.0 / len(ROLES))  # no pitch: trust the detector
            return np.stack([geometry_prior(b, self.pitch, H) for b in dets.xyxy]) if len(dets.xyxy) else \
                np.zeros((0, len(ROLES)))
        geo = np.full((len(dets.xyxy), len(ROLES)), 1.0 / len(ROLES))
        if not cfg.detection.role_classes:  # COCO weights outside FPV: no evidence for a role
            geo[:] = 0.02
            geo[:, ROLES.index("other")] = 0.92
        return geo

    def umpire_pose(self, frame: np.ndarray) -> np.ndarray | None:
        """Keypoints of the most likely signalling umpire in a follow-up shot: the largest, well-framed person."""
        r = self.pose(frame, **self.pose_kw)[0]
        if r.keypoints is None or len(r.boxes) == 0:
            return None
        H = frame.shape[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        h = xyxy[:, 3] - xyxy[:, 1]
        i = int(np.argmax(h))
        if h[i] < 0.3 * H:
            return None
        kp = np.concatenate([r.keypoints.xy[i].cpu().numpy(), r.keypoints.conf[i].cpu().numpy()[:, None]], 1)
        return normalise(kp)


def analyse(video: str, cfg, info, shots, wins) -> tuple[list, dict, dict]:
    """Returns per-frame records (None outside scope), per-window pose sequences, stats."""
    an = Analyzer(cfg)
    N = shots[-1].end if shots else 0   # frame count as decoded by ffmpeg in pass 1 (metadata can be off)
    frame_shot = np.zeros(N + 1, int)
    for s in shots:
        frame_shot[s.start:s.end] = s.shot_id
    frame_win = np.full(N + 1, -1)
    for w in wins:
        frame_win[w.start:w.end] = w.delivery_id
    in_scope = np.ones(N + 1, bool) if cfg.detection.scope == "all" else frame_win >= 0
    view_of = {s.shot_id: s.view for s in shots}

    recs: list[dict | None] = [None] * N
    pose_seq: dict[int, list] = {w.delivery_id: [] for w in wins}
    pose_frames: dict[int, list] = {w.delivery_id: [] for w in wins}
    fpv_end = {w.delivery_id: w.fpv_end for w in wins}
    shot_buf: list[dict] = []
    cur_shot = -1
    reader = FrameReader(video)
    t0, n_det = time.time(), 0
    det_time = 0.0

    def flush():
        if shot_buf:
            mode = "geo_temp" if cfg.roles.use_temporal_vote else ("geo" if cfg.roles.use_geometry else "det")
            refine_shot(shot_buf, mode, cfg.roles.max_umpires)
            shot_buf.clear()

    # jump over long stretches outside the scope instead of grabbing every frame (only a few windows of a match wanted)
    jump = {}
    if cfg.detection.get("seek_gaps", False):
        on = np.flatnonzero(in_scope[:N])
        for a, b in zip(np.r_[-1, on], np.r_[on, N]):
            if b - a > 500:
                jump[int(a) + 1] = int(b)
    skip_until = 0
    for i in tqdm(range(len(recs)), desc="pass2 analyse", mininterval=10):
        if i in jump:
            skip_until = jump[i]
            if skip_until >= N:
                break
            reader.seek(skip_until)
        if i < skip_until:
            continue
        frame = reader.read(decode=bool(in_scope[i]))
        if frame is None:
            recs = recs[:i]
            break
        sid = int(frame_shot[i])
        if sid != cur_shot:
            flush()
            cur_shot = sid
            an.new_shot()
            if cfg.tracking.reset_on_shot:
                an.tracker.reset()
        if not in_scope[i] or i % cfg.detection.stride:
            continue
        ts = time.time()
        dets = an.tracker(frame)
        view = view_of.get(sid, "unknown")
        geo = an.geo_probs(frame, dets, view, i)
        rec = {"tracks": dets.track_id.tolist(), "xyxy": dets.xyxy, "conf": dets.conf, "det_probs": dets.role_probs,
               "geo_probs": geo}
        recs[i] = rec
        shot_buf.append(rec)
        did = int(frame_win[i])
        if did >= 0 and i >= fpv_end[did] and (i - fpv_end[did]) % cfg.activity.pose_stride == 0:
            pose_seq[did].append(an.umpire_pose(frame))
            pose_frames[did].append(i)
        det_time += time.time() - ts
        n_det += 1
    flush()
    reader.release()
    stats = {"pass2_s": time.time() - t0, "frames_analysed": n_det,
             "analysis_fps": n_det / det_time if det_time else 0.0}
    _log(f"pass2: {stats}")
    return recs, {"seq": pose_seq, "frames": pose_frames}, stats


# ----------------------------------------------------------------------------------------------- outcomes
def classify_windows(cfg, info, wins, pose, next_start: dict | None = None) -> list[dict]:
    """next_start: {delivery_id: start of the following window}, needed only when `wins` is a subset of the video's windows."""
    video_model = None
    if cfg.activity.video_model:
        from cricketcv.activity.video_model import ClipStore, clip_end, load_video_model

        video_model = load_video_model(cfg.activity.video_model, cfg.device)
    gesture = None
    if cfg.activity.gesture == "learned":
        from cricketcv.activity.pose_model import load_pose_model

        gesture = load_pose_model(cfg.activity.gesture_model, cfg.device)
    fusion = None
    if cfg.activity.fusion_model:
        if gesture is None:
            raise ValueError("activity.fusion_model was fitted on the learned umpire-signal model: "
                             "set activity.gesture=learned and activity.gesture_model")
        import joblib

        fusion = joblib.load(cfg.activity.fusion_model)
    leg_bye = None
    if cfg.activity.get("leg_bye_model"):
        from cricketcv.activity.video_model import LegByeModel

        leg_bye = LegByeModel(cfg.activity.leg_bye_model, cfg.device)
    after = [next_start.get(w.delivery_id) if next_start is not None else wins[n + 1].start if n + 1 < len(wins) else None
             for n, w in enumerate(wins)]
    ends = [w.end for w in wins]
    vote = None   # a second group of video models with an equal say in the main decision
    if video_model and cfg.activity.get("vote_model"):
        vote = load_video_model(cfg.activity.vote_model, cfg.device)
    vote_ends = [clip_end(w.start, w.end, nxt, info.fps) for w, nxt in zip(wins, after)] if vote and vote.extend_clip else ends
    if video_model:
        if getattr(video_model, "extend_clip", False):
            ends = [clip_end(w.start, w.end, nxt, info.fps) for w, nxt in zip(wins, after)]
        # each reader can hold ~3 GB on a long match, hence at most 4
        store = video_model.clips = ClipStore(min(4, int(cfg.render.get("workers", 1))))
        clips = []
        if leg_bye:
            for m in leg_bye.models:
                m.clips, m._box_cache = store, video_model._box_cache
        if vote:
            vote._box_cache = video_model._box_cache
            vote.clips = store
        for w, nxt, end, vote_end in zip(wins, after, ends, vote_ends):
            clips.append(video_model.clip(info.path, w.start, end, w.fpv_end))
            if vote:
                clips.append(vote.clip(info.path, w.start, vote_end, w.fpv_end))
            if leg_bye:
                e = leg_bye.end(w.start, w.end, nxt, info.fps)
                clips += [leg_bye.models[0].clip(info.path, w.start, e, w.fpv_end, ph) for ph in leg_bye.phases]
        store.prefetch(clips)
    out = []
    for n, w in enumerate(wins):
        seq = pose["seq"][w.delivery_id]
        eff_fps = info.fps / cfg.activity.pose_stride
        gp, sig_idx = classify_sequence(seq, eff_fps)
        if gesture is not None:  # the rules still locate the signal frame for the banner
            gp = gesture(seq)
        pose_p = gesture_to_outcome_probs(gp)
        video_p = video_model.predict(info.path, w.start, ends[n], w.fpv_end) if video_model else None
        groups, second = [video_p], None
        if vote:
            groups.append(vote.predict(info.path, w.start, vote_ends[n], w.fpv_end))
        if leg_bye and leg_bye.votes:
            looked, q = leg_bye.look(info.path, w.start, w.end, w.fpv_end, after[n], info.fps)
            groups.append(q)
        if len(groups) > 1:
            video_p = np.mean(groups, 0)
        outcome, conf, p = combine(pose_p, video_p, fusion, cfg.activity.min_signal_conf)
        if leg_bye and outcome in leg_bye.corrects and outcome == OUTCOMES[int(np.argmax(p))]:
            second = looked if leg_bye.votes else leg_bye.look(info.path, w.start, w.end, w.fpv_end, after[n], info.fps)[0]
            p = leg_bye_stage(p, second, leg_bye.threshold, leg_bye.corrects)
            outcome, conf = OUTCOMES[int(np.argmax(p))], float(p.max())
        sig_frame = pose["frames"][w.delivery_id][sig_idx] if sig_idx is not None else None
        out.append({
            "delivery_id": w.delivery_id, "start_frame": int(w.start), "end_frame": int(w.end),
            "start_s": round(w.start / info.fps, 3), "end_s": round(w.end / info.fps, 3),
            "fpv_shot_id": w.fpv_shot_id, "outcome": outcome, "outcome_conf": round(conf, 4),
            "boundary": outcome in ("boundary_four", "boundary_six"),
            "probs": {k: round(float(v), 4) for k, v in zip(OUTCOMES, p)},
            "stream_probs": {
                "video": None if video_p is None else {k: round(float(v), 4) for k, v in zip(OUTCOMES, video_p)},
                "pose": {k: round(float(v), 4) for k, v in zip(OUTCOMES, pose_p)},
                **({} if second is None else {"leg_bye_stage": round(second, 4)}),
            },
            "gesture_probs": {k: round(float(v), 4) for k, v in zip(GESTURES, gp)},
            "umpire_signal_frame": None if sig_frame is None else int(sig_frame),
        })
    if video_model:
        store.close()  # decord holds gigabytes after a long match; the export pass needs none of it
    return out


# ----------------------------------------------------------------------------------------------- pass 3
def banner_span(d: dict, n: int) -> tuple[int, int]:
    """Frames [a, b) that show a delivery's banner: n frames from the umpire signal, or the last n of its window. Never past
    the window's end, where the next ball may already be running."""
    last = max(d["start_frame"], d["end_frame"] - n)
    a = last if d["umpire_signal_frame"] is None else min(d["umpire_signal_frame"], last)
    return a, min(a + n, d["end_frame"])


def chunk_bounds(n: int, workers: int) -> list[tuple[int, int]]:
    """Split n frames into equal parts, one per worker."""
    if workers <= 1 or n < 50 * workers:
        return [(0, n)]
    cut = [round(n * k / workers) for k in range(workers + 1)]
    return list(zip(cut, cut[1:]))


def export(video: str, out_dir: Path, cfg, info, shots, wins, recs, deliveries, analysis_fps: float) -> None:
    """Overlay video + frames.jsonl/csv. With render.workers > 1 the video is rendered in parts side by side, then joined."""
    parts = chunk_bounds(len(recs), int(cfg.render.get("workers", 1)) if cfg.render.enabled else 1)
    args = (video, cfg, info, shots, wins, recs, deliveries, analysis_fps)
    audio = video if cfg.render.keep_audio else None
    if len(parts) == 1:
        _export_part(out_dir, 0, len(recs), audio, *args)
        return
    import multiprocessing as mp
    import shutil

    # fork shares the per-frame records; OpenCV's thread pool does not survive a fork, so it is off from here on
    cv2.setNumThreads(0)
    gc.collect()
    gc.freeze()   # otherwise each worker's garbage collector copies the shared records
    ctx = mp.get_context("fork")
    dirs = [out_dir / f".part{k:02d}" for k in range(len(parts))]

    def render(which: list[int], seek: bool) -> None:
        procs = []
        for k in which:
            shutil.rmtree(dirs[k], ignore_errors=True)
            dirs[k].mkdir(parents=True)
            procs.append(ctx.Process(target=_export_part, args=(dirs[k], *parts[k], None, *args, seek)))
            procs[-1].start()
        for p in procs:
            p.join()
        if any(p.exitcode for p in procs):
            raise RuntimeError(f"render workers failed: {[p.exitcode for p in procs]}")

    render(list(range(len(parts))), seek=True)
    # Seeking is fast but not exact on every file. Part 0 starts at frame 0; if the frames that follow part k are the ones
    # part k+1 started with, part k+1 is aligned too. Parts that are not are rendered again, reading from the start.
    bad = [k + 1 for k in range(len(parts) - 1) if (dirs[k] / "tail").read_text() != (dirs[k + 1] / "head").read_text()]
    if bad:
        _log(f"seek was not exact for parts {bad} of {len(parts)}: rendering from part {bad[0]} again without seeking")
        render(list(range(bad[0], len(parts))), seek=False)
    with open(out_dir / "frames.jsonl", "wb") as f:
        for d in dirs:
            f.write((d / "frames.jsonl").read_bytes())
    with open(out_dir / "frames.csv", "wb") as f:
        for k, d in enumerate(dirs):
            b = (d / "frames.csv").read_bytes()
            f.write(b if k == 0 else b.split(b"\n", 1)[1])   # one header
    join_videos([d / "output.mp4" for d in dirs], out_dir / "output.mp4", audio)
    for d in dirs:
        shutil.rmtree(d)


def _export_part(out_dir: Path, first: int, last: int, audio: str | None, video: str, cfg, info, shots, wins, recs, deliveries,
                 analysis_fps: float, seek: bool = False) -> None:
    frame_shot = {}
    for s in shots:
        for f in range(max(s.start, first), min(s.end, last)):
            frame_shot[f] = (s.shot_id, s.view)
    frame_win = np.full(len(recs) + 1, -1)
    for w in wins:
        frame_win[w.start:w.end] = w.delivery_id
    banners = [(*banner_span(d, int(cfg.render.banner_seconds * info.fps)), d["outcome"], d["outcome_conf"])
               for d in deliveries]
    fw = FrameWriter(out_dir)
    writer = None
    cap = None
    if cfg.render.enabled:
        writer = FFmpegWriter(out_dir / "output.mp4", info.width, info.height, info.fps, cfg.render.crf,
                              cfg.render.preset)
        cap = cv2.VideoCapture(video)
        if seek and first:
            cap.set(cv2.CAP_PROP_POS_FRAMES, first)
        else:
            for _ in range(first):
                cap.grab()
        head = hashlib.md5()
    for i in tqdm(range(first, last), desc="pass3 export", mininterval=10, disable=first > 0):
        sid, view = frame_shot.get(i, (0, "unknown"))
        did = int(frame_win[i])
        rec = {"frame": i, "time_s": round(i / info.fps, 3), "shot_id": int(sid), "view": view,
               "delivery_id": None if did < 0 else did, "persons": []}
        r = recs[i]
        if r is not None:
            for k in range(len(r["tracks"])):
                rec["persons"].append({
                    "track_id": int(r["tracks"][k]), "role": ROLES[int(r["role"][k])],
                    "role_conf": round(float(r["role_conf"][k]), 4), "det_conf": round(float(r["conf"][k]), 4),
                    "bbox_xyxy": [round(float(v), 1) for v in r["xyxy"][k]]})
        fw.write(rec)
        if writer is not None:
            ok, img = cap.read()
            if not ok:
                break
            if i < first + 3:
                head.update(img.tobytes())
            banner = None
            for (b0, b1, oc, cf) in banners:
                if b0 <= i < b1:
                    banner = (oc, cf, (i - b0) / max(b1 - b0, 1))
            from cricketcv.viz.render import render_frame

            writer.write(render_frame(img, rec, banner, analysis_fps, len(recs), deliveries, cfg.render.timeline))
    fw.close()
    if writer is not None:
        tail = hashlib.md5()
        for _ in range(3 if last < len(recs) else 0):
            ok, img = cap.read()
            tail.update(img.tobytes() if ok else b"")
        if (first, last) != (0, len(recs)):   # checked in export()
            (out_dir / "head").write_text(head.hexdigest())
            (out_dir / "tail").write_text(tail.hexdigest())
        cap.release()
        writer.close(audio_src=audio)


def analysis_key(video: str, cfg) -> str:
    """Identifies everything passes 1 and 2 depend on: video, code-relevant config and the weight files' contents."""
    from omegaconf import OmegaConf

    c = OmegaConf.to_container(cfg, resolve=True)
    act = {k: c["activity"][k] for k in ("pose_weights", "pose_stride", "pose_imgsz")}
    h = hashlib.md5(json.dumps([Path(video).name, Path(video).stat().st_size, c["segmentation"], c["detection"],
                                c["tracking"], c["roles"], act], sort_keys=True).encode())
    for w in (c["detection"]["weights"], c["segmentation"]["view_probe_weights"]):
        if Path(w).is_file():
            h.update(Path(w).read_bytes())
    return h.hexdigest()


def check_weights(cfg) -> None:
    """Fail before the slow passes, with the fix in the message, if one of our trained models is missing."""
    d, a = cfg.detection, cfg.activity
    need = [d.weights if d.role_classes else None, a.gesture_model if a.gesture == "learned" else None, a.video_model,
            a.fusion_model, a.get("vote_model"), a.get("leg_bye_model"), cfg.segmentation.view_probe_weights if cfg.segmentation.view_classifier == "probe" else None]
    missing = [str(w) for w in need if w and not Path(w).exists()]
    if missing:
        raise FileNotFoundError(f"missing trained weights: {', '.join(missing)}. Run: bash scripts/download_weights.sh")


def run(video: str | Path, out_dir: str | Path, cfg) -> dict:
    video, out_dir = str(video), Path(out_dir)
    if not cfg.get("analysis_only"):
        check_weights(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = probe(video)
    _log(f"{video}: {info.width}x{info.height} @ {info.fps:.2f} fps, {info.n_frames} frames")
    cache = Path(cfg.analysis_cache) if cfg.get("analysis_cache") else None
    key = analysis_key(video, cfg) if cache else None
    saved = pickle.loads(cache.read_bytes()) if cache and cache.exists() else None
    if saved and saved["key"] == key:
        _log(f"passes 1 and 2 reused from {cache}")
        shots, wins, s1, recs, pose, s2 = saved["data"]
    else:
        shots, wins, s1 = segment(video, cfg, info)
        recs, pose, s2 = analyse(video, cfg, info, shots, wins)
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps({"key": key, "data": (shots, wins, s1, recs, pose, s2)}))
            tmp.replace(cache)
    if cfg.get("analysis_only"):
        _log(f"analysis only: {cache}")
        return {}
    t2 = time.time()
    deliveries = classify_windows(cfg, info, wins, pose)
    t3 = time.time()
    export(video, out_dir, cfg, info, shots, wins, recs, deliveries, s2["analysis_fps"])
    s3 = {"outcomes_s": t3 - t2, "pass3_s": time.time() - t3}
    from omegaconf import OmegaConf

    events = {"video": Path(video).name, "fps": info.fps, "n_frames": len(recs), "width": info.width,
              "height": info.height, "config": OmegaConf.to_container(cfg, resolve=True),
              "runtime": {**s1, **s2, **s3}, "shots": [s.to_dict() for s in shots], "deliveries": deliveries}
    write_events(out_dir / "events.json", events)
    _log(f"done -> {out_dir} ({len(deliveries)} deliveries: {dict(Counter(d['outcome'] for d in deliveries))})")
    return events


def summary_line(events: dict) -> str:
    return json.dumps({d["delivery_id"]: [d["outcome"], d["outcome_conf"]] for d in events["deliveries"]})
