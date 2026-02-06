from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def normalize_glyph(glyph: np.ndarray, size: int = 32) -> np.ndarray:
    if glyph.ndim == 3:
        glyph = cv2.cvtColor(glyph, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(glyph, (size, size), interpolation=cv2.INTER_AREA)
    normalized = resized.astype("float32") / 255.0
    return normalized


def normalize_glyphs(glyphs: list[np.ndarray], size: int = 32) -> list[np.ndarray]:
    return [normalize_glyph(glyph, size=size) for glyph in glyphs]
