"""Video reading/writing helpers built on OpenCV + ffmpeg subprocesses."""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    n_frames: int

    @property
    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.fps else 0.0


def probe(path: str | Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    info = VideoInfo(str(path), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     float(fps), int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    return info


def iter_small_frames(path: str | Path, width: int, height: int) -> Iterator[np.ndarray]:
    """Decode every frame downscaled by ffmpeg (multi-threaded, much faster than full-res OpenCV)."""
    cmd = ["ffmpeg", "-v", "error", "-threads", "0", "-i", str(path), "-map", "0:v:0", "-vf",
           f"scale={width}:{height}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=width * height * 3 * 16)
    nbytes = width * height * 3
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(height, width, 3)
    finally:
        proc.stdout.close()
        proc.wait()


class FrameReader:
    """Sequential full-resolution reader that can cheaply skip frames (grab without decode)."""

    def __init__(self, path: str | Path):
        self.cap = cv2.VideoCapture(str(path))
        self.idx = 0

    def read(self, decode: bool = True) -> np.ndarray | None:
        if decode:
            ok, frame = self.cap.read()
        else:
            ok, frame = self.cap.grab(), None
        self.idx += 1
        return frame if ok and decode else (np.empty(0) if ok else None)

    def seek(self, idx: int) -> None:
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        self.idx = idx

    def release(self) -> None:
        self.cap.release()


class FFmpegWriter:
    """Pipe BGR frames into ffmpeg -> H.264 MP4; optionally copy audio from the source afterwards."""

    def __init__(self, out_path: str | Path, width: int, height: int, fps: float, crf: int = 23,
                 preset: str = "veryfast"):
        self.out_path = Path(out_path)
        self.tmp_path = self.out_path.with_suffix(".noaudio.mp4")
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
               "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.tmp_path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self, audio_src: str | Path | None = None, start_s: float = 0.0, dur_s: float | None = None) -> Path:
        self.proc.stdin.close()
        self.proc.wait()
        if audio_src and has_audio(audio_src):
            cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(self.tmp_path), "-ss", f"{start_s:.3f}"]
            if dur_s:
                cmd += ["-t", f"{dur_s:.3f}"]
            cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
                    "-shortest", "-movflags", "+faststart", str(self.out_path)]
            subprocess.run(cmd, check=True)
            self.tmp_path.unlink()
        else:
            shutil.move(self.tmp_path, self.out_path)
        return self.out_path


def join_videos(parts: list[Path], out: Path, audio_src: str | Path | None = None) -> Path:
    """Join parts made by FFmpegWriter without re-encoding, then add the source's audio."""
    lst = Path(out).with_suffix(".txt")
    lst.write_text("".join(f"file '{Path(p).resolve()}'\n" for p in parts))
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst)]
    if audio_src and has_audio(audio_src):
        cmd += ["-i", str(audio_src), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                "-c:a", "copy" if audio_codec(audio_src) == "aac" else "aac", "-shortest"]   # re-encoding 3 h of sound takes minutes
    else:
        cmd += ["-map", "0:v:0", "-c", "copy"]
    subprocess.run([*cmd, "-movflags", "+faststart", str(out)], check=True)
    lst.unlink()
    return Path(out)


def audio_codec(path: str | Path) -> str:
    """Codec name of the first audio stream, "" if there is none."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=codec_name", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True)
    return (r.stdout.split() or [""])[0].strip(",")


def has_audio(path: str | Path) -> bool:
    return bool(audio_codec(path))


def cut_clip(src: str | Path, dst: str | Path, start_s: float, dur_s: float) -> Path:
    """Frame-accurate re-encoded cut (used for demo clips and tests)."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start_s:.3f}", "-i", str(src), "-t", f"{dur_s:.3f}",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", str(dst)], check=True)
    return Path(dst)
