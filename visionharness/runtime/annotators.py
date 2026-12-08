"""Minimalist OpenCV bounding-box annotator for VisionHarness."""

from typing import List, Optional, Tuple
import cv2
import numpy as np
import supervision as sv


# BGR for Apple / Sky Blue (#60A5FA)
DEFAULT_BOX_COLOR_BGR: Tuple[int, int, int] = (250, 165, 96)


def _draw_dotted_segment(
    img: np.ndarray,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int = 1,
    dot_len: int = 3,
    gap_len: int = 4,
) -> None:
    """Draw a clean dotted/short-dashed segment between p1 and p2."""
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    dist = float(np.hypot(dx, dy))
    if dist < 1.0:
        return
    step = dot_len + gap_len
    ux = dx / dist
    uy = dy / dist
    pos = 0.0
    while pos < dist:
        end_pos = min(pos + dot_len, dist)
        sx = int(round(x1 + ux * pos))
        sy = int(round(y1 + uy * pos))
        ex = int(round(x1 + ux * end_pos))
        ey = int(round(y1 + uy * end_pos))
        cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        pos += step


def draw_dotted_detections(
    scene: np.ndarray,
    detections: sv.Detections,
    labels: Optional[List[str]] = None,
    color: Tuple[int, int, int] = DEFAULT_BOX_COLOR_BGR,
    thickness: int = 1,
    draw_boxes: bool = True,
) -> np.ndarray:
    """Draw thin bluish dotted bounding boxes with clean shadow-only text labels (no fills)."""
    if detections is None or len(detections) == 0:
        return scene

    h, w = scene.shape[:2]
    for i, xyxy in enumerate(detections.xyxy):
        x1 = max(0, min(w - 1, int(round(xyxy[0]))))
        y1 = max(0, min(h - 1, int(round(xyxy[1]))))
        x2 = max(0, min(w - 1, int(round(xyxy[2]))))
        y2 = max(0, min(h - 1, int(round(xyxy[3]))))

        if draw_boxes:
            _draw_dotted_segment(scene, (x1, y1), (x2, y1), color, thickness=thickness)
            _draw_dotted_segment(scene, (x2, y1), (x2, y2), color, thickness=thickness)
            _draw_dotted_segment(scene, (x2, y2), (x1, y2), color, thickness=thickness)
            _draw_dotted_segment(scene, (x1, y2), (x1, y1), color, thickness=thickness)

        if labels and i < len(labels) and labels[i]:
            text = labels[i]
            ty = y1 - 6 if y1 >= 18 else min(h - 6, y2 + 14)
            tx = max(2, x1)
            cv2.putText(
                scene,
                text,
                (tx + 1, ty + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                scene,
                text,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

    return scene
