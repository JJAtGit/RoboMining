"""ROS images -> JPEG for Gemini, and drawing the answers back on them."""
from __future__ import annotations

import cv2
import numpy as np

COLORS = [(0, 200, 255), (255, 120, 0), (60, 220, 60), (230, 60, 230), (0, 90, 255), (255, 220, 0),
          (180, 180, 255), (40, 160, 160)]


def to_bgr(msg, bridge):
    """sensor_msgs/Image -> BGR array (cv_bridge handles rgb8, bgr8, mono8, ...)."""
    return bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")


def to_jpeg(img: np.ndarray, max_size: int = 1024, quality: int = 85) -> bytes:
    """JPEG bytes, scaled down so the longer side is at most ``max_size`` (Gemini's points are
    normalised, so scaling does not change them)."""
    h, w = img.shape[:2]
    s = max_size / max(h, w)
    if s < 1.0:
        img = cv2.resize(img, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def annotate(img: np.ndarray, boxes=(), points=(), title: str = "") -> np.ndarray:
    """A copy of ``img`` with labelled boxes ({'box_px', 'label'}) and points ({'px', 'label'})."""
    out = img.copy()
    font, fs = cv2.FONT_HERSHEY_SIMPLEX, max(0.4, out.shape[1] / 1600)
    th = max(1, out.shape[1] // 640)

    def label(text, x, y, color):
        (tw, tht), _ = cv2.getTextSize(text, font, fs, 1)
        y = max(int(y), tht + 4)
        cv2.rectangle(out, (int(x), y - tht - 4), (int(x) + tw + 4, y), color, -1)
        cv2.putText(out, text, (int(x) + 2, y - 3), font, fs, (0, 0, 0), 1, cv2.LINE_AA)

    for i, b in enumerate(boxes):
        c = COLORS[i % len(COLORS)]
        u0, v0, u1, v1 = (int(round(v)) for v in b["box_px"])
        cv2.rectangle(out, (u0, v0), (u1, v1), c, th + 1)
        label(b.get("label", ""), u0, v0, c)
    for i, p in enumerate(points):
        c = COLORS[i % len(COLORS)]
        u, v = (int(round(x)) for x in p["px"])
        cv2.circle(out, (u, v), 6 * th, c, -1)
        cv2.circle(out, (u, v), 6 * th, (0, 0, 0), 1)
        text = p.get("label", "")
        if p.get("node"):
            text += f" ~{p['node']}"
        label(text, u + 8 * th, v, c)
    if title:
        label(title[:120], 4, 4 + 20 * fs * 1.5, (230, 230, 230))
    return out
