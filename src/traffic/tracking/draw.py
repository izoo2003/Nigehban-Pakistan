"""Draw tracked boxes with their IDs."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from traffic.detection.draw import draw_labeled_box
from traffic.tracking.tracker import Track

# The golden-ratio step spreads consecutive IDs across distant hues.
_HUE_STEP = 0.618033988749895


def track_color(track_id: int) -> tuple[int, int, int]:
    """A stable BGR color per ID, so an ID switch shows up as a color change."""
    hue = (track_id * _HUE_STEP) % 1.0
    return _hsv_to_bgr(hue, 0.85, 0.95)


def draw_tracks(image: NDArray[np.uint8], tracks: Sequence[Track]) -> NDArray[np.uint8]:
    """Return a copy of `image` with each track's box labelled `#id class conf`."""
    canvas = image.copy()
    for track in tracks:
        d = track.detection
        label = f"#{track.track_id} {d.class_name} {d.confidence:.2f}"
        draw_labeled_box(canvas, d.xyxy, label, track_color(track.track_id))
    return canvas


def _hsv_to_bgr(h: float, s: float, v: float) -> tuple[int, int, int]:
    sector = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r, g, b = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][sector]
    return round(b * 255), round(g * 255), round(r * 255)
