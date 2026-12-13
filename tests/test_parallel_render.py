import cv2
import numpy as np
from omegaconf import OmegaConf

from cricketcv.io.video import FFmpegWriter, probe
from cricketcv.pipeline import chunk_bounds, export
from cricketcv.segmentation.shots import Shot
from cricketcv.segmentation.windows import Window


def test_chunks_cover_everything_once():
    for n, w in ((1000, 4), (100, 8), (807300, 8), (10, 3)):
        c = chunk_bounds(n, w)
        assert c[0][0] == 0 and c[-1][1] == n and all(a[1] == b[0] for a, b in zip(c, c[1:])) and all(a < b for a, b in c)


def test_parallel_render_matches_serial(tmp_path, monkeypatch):
    src = tmp_path / "src.mp4"
    w = FFmpegWriter(src, 320, 180, 25.0)
    for i in range(400):
        f = np.full((180, 320, 3), 40, np.uint8)
        cv2.rectangle(f, (i % 300, 60), (i % 300 + 20, 120), (0, 200, 255), -1)
        w.write(f)
    w.close()
    info = probe(src)
    recs = [None if i % 7 == 0 else {"tracks": [1], "xyxy": np.array([[i % 300, 60, i % 300 + 20, 120]], float), "conf": np.array([0.9]),
                                     "role": np.array([0]), "role_conf": np.array([0.8])} for i in range(400)]
    shots, wins = [Shot(0, 0, 180, "fpv"), Shot(1, 180, 400, "closeup")], [Window(0, 10, 300, 0, 180)]
    dels = [{"start_frame": 10, "end_frame": 300, "umpire_signal_frame": 150, "outcome": "wide", "outcome_conf": 0.7}]
    out = {}
    for n in (1, 4):
        cfg = OmegaConf.create({"render": {"enabled": True, "banner_seconds": 3.0, "crf": 18, "preset": "veryfast", "keep_audio": True,
                                           "timeline": True, "workers": n}})
        d = tmp_path / str(n)
        d.mkdir()
        export(str(src), d, cfg, info, shots, wins, recs, dels, 15.0)
        cap, fr = cv2.VideoCapture(str(d / "output.mp4")), []
        while (x := cap.read())[0]:
            fr.append(x[1].astype(int))
        out[n] = ((d / "frames.jsonl").read_bytes(), (d / "frames.csv").read_bytes(), fr)
        assert sorted(p.name for p in d.iterdir()) == ["frames.csv", "frames.jsonl", "output.mp4"]
    assert out[1][:2] == out[4][:2]
    assert len(out[1][2]) == len(out[4][2]) == 400
    assert max(np.abs(a - b).mean() for a, b in zip(out[1][2], out[4][2])) < 2.5   # same frames, encoded separately

    # a file on which seeking lands on the wrong frame: noticed, and rendered again from the start
    real = cv2.VideoCapture

    class BadSeek:
        def __init__(self, v):
            self.c = real(v)

        def set(self, prop, v):
            return self.c.set(prop, v + 7)

        def __getattr__(self, k):
            return getattr(self.c, k)

    monkeypatch.setattr(cv2, "VideoCapture", BadSeek)
    d = tmp_path / "bad"
    d.mkdir()
    export(str(src), d, cfg, info, shots, wins, recs, dels, 15.0)
    monkeypatch.undo()
    cap = cv2.VideoCapture(str(d / "output.mp4"))
    for f in out[1][2]:
        assert np.abs(cap.read()[1].astype(int) - f).mean() < 2.5
    assert (d / "frames.csv").read_bytes() == out[1][1]


def test_clip_store_reads_ahead_and_once(tmp_path, monkeypatch):
    from cricketcv.activity import video_model as vm

    src = tmp_path / "v.mp4"
    w = FFmpegWriter(src, 64, 48, 25.0)
    for i in range(60):
        w.write(np.full((48, 64, 3), 4 * i, np.uint8))
    w.close()
    clips = [(str(src), np.arange(k, k + 4), None, 32) for k in range(0, 48, 4)]
    want = [vm.load_frames(*c) for c in clips]
    for n in (1, 2):
        s = vm.ClipStore(n)
        s.prefetch(clips)
        assert all(np.array_equal(s.get(*c), x) for c, x in zip(clips, want))
        s.close()
    s, calls = vm.ClipStore(), []
    monkeypatch.setattr(vm, "load_frames", lambda *c: calls.append(1) or want[0])
    s.get(*clips[0]), s.get(*clips[0])
    assert len(calls) == 1
