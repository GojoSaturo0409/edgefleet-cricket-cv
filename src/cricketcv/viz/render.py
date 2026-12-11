"""Overlay renderer: role boxes, event banner, HUD and an outcome timeline strip."""
from __future__ import annotations

import cv2
import numpy as np

ROLE_COLOURS = {  # BGR
    "striker": (0, 140, 255),        # orange
    "non_striker": (0, 230, 255),    # yellow
    "umpire": (255, 255, 255),       # white (drawn with a black outline)
    "wicketkeeper": (200, 60, 160),  # purple
    "other": (150, 150, 150),        # grey
}
EVENT_COLOURS = {
    "wide": (230, 140, 30),          # blue
    "leg_bye": (170, 170, 0),        # teal
    "boundary_four": (60, 180, 60),  # green
    "boundary_six": (40, 40, 220),   # red
    "normal": (120, 120, 120),       # grey
    "wicket": (0, 0, 0),
    "no_ball": (0, 120, 200),
}
EVENT_TEXT = {"wide": "WIDE", "leg_bye": "LEG BYE", "boundary_four": "FOUR", "boundary_six": "SIX",
              "normal": "NO SIGNAL", "wicket": "WICKET", "no_ball": "NO BALL"}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _text(img, txt, org, scale, colour, thick=1, outline=(0, 0, 0)):
    cv2.putText(img, txt, org, FONT, scale, outline, thick + 2, cv2.LINE_AA)
    cv2.putText(img, txt, org, FONT, scale, colour, thick, cv2.LINE_AA)


def draw_persons(img: np.ndarray, persons: list[dict]) -> None:
    s = img.shape[0] / 720
    for p in persons:
        x1, y1, x2, y2 = (int(round(v)) for v in p["bbox_xyxy"])
        c = ROLE_COLOURS.get(p["role"], (150, 150, 150))
        if p["role"] == "umpire":
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 0, 0), max(3, int(4 * s)))
        cv2.rectangle(img, (x1, y1), (x2, y2), c, max(1, int(2 * s)))
        label = f"#{p['track_id']} {p['role'].upper()} {p['role_conf']:.2f}"
        (tw, th), _ = cv2.getTextSize(label, FONT, 0.45 * s, 1)
        ty = max(y1 - 4, th + 4)
        cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), c, -1)
        cv2.putText(img, label, (x1 + 2, ty - 2), FONT, 0.45 * s, (0, 0, 0), 1, cv2.LINE_AA)


def draw_banner(img: np.ndarray, outcome: str, conf: float, age_frac: float) -> None:
    H, W = img.shape[:2]
    s = H / 720
    c = EVENT_COLOURS.get(outcome, (120, 120, 120))
    txt = f"{EVENT_TEXT.get(outcome, outcome.upper())}  ·  {conf:.2f}".replace("·", "|")
    (tw, th), _ = cv2.getTextSize(txt, FONT, 1.3 * s, 3)
    bx1, by1 = (W - tw) // 2 - int(24 * s), int(18 * s)
    bx2, by2 = (W + tw) // 2 + int(24 * s), by1 + th + int(28 * s)
    overlay = img.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), c, -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)
    cv2.putText(img, txt, ((W - tw) // 2, by2 - int(14 * s)), FONT, 1.3 * s, (255, 255, 255), 3, cv2.LINE_AA)
    if age_frac < 0.15:  # short border flash when the event appears
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), c, max(4, int(10 * s)))


def draw_hud(img: np.ndarray, delivery_no: int | None, view: str, fps: float) -> None:
    s = img.shape[0] / 720
    lines = [f"Delivery: {'-' if delivery_no is None else delivery_no + 1}", f"View: {view}", f"FPS: {fps:.1f}"]
    x, y = int(12 * s), img.shape[0] - int(70 * s)
    cv2.rectangle(img, (x - 6, y - int(18 * s)), (x + int(170 * s), y + int(42 * s)), (0, 0, 0), -1)
    for i, t in enumerate(lines):
        _text(img, t, (x, y + int(i * 20 * s)), 0.5 * s, (255, 255, 255))


def draw_timeline(img: np.ndarray, frame: int, n_frames: int, deliveries: list[dict]) -> None:
    H, W = img.shape[:2]
    h = max(6, int(10 * H / 720))
    y0 = H - h
    cv2.rectangle(img, (0, y0), (W, H), (30, 30, 30), -1)
    for d in deliveries:
        x1 = int(d["start_frame"] / n_frames * W)
        x2 = max(x1 + 2, int(d["end_frame"] / n_frames * W))
        cv2.rectangle(img, (x1, y0), (x2, H), EVENT_COLOURS.get(d["outcome"], (120, 120, 120)), -1)
    cx = int(frame / max(n_frames, 1) * W)
    cv2.line(img, (cx, y0 - 4), (cx, H), (255, 255, 255), 2)


def render_frame(img: np.ndarray, rec: dict, banner: tuple[str, float, float] | None, fps: float,
                 n_frames: int, deliveries: list[dict], timeline: bool = True) -> np.ndarray:
    draw_persons(img, rec["persons"])
    if banner is not None:
        draw_banner(img, *banner)
    draw_hud(img, rec["delivery_id"], rec["view"], fps)
    if timeline:
        draw_timeline(img, rec["frame"], n_frames, deliveries)
    return img
