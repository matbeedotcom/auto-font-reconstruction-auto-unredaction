from __future__ import annotations

import numpy as np

from font_ai.types import BoundingBox


def segment_glyphs(image: np.ndarray, bbox: BoundingBox) -> list[np.ndarray]:
    x1, y1, x2, y2 = map(int, bbox.to_tuple())
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return []
    return [crop]
