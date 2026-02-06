from __future__ import annotations

import numpy as np


def estimate_spacing(glyphs: list[np.ndarray]) -> tuple[float, float]:
    if not glyphs:
        return 0.0, 0.0
    heights = [glyph.shape[0] for glyph in glyphs]
    avg_height = float(sum(heights)) / len(heights)
    letter_spacing = avg_height * 0.1
    line_spacing = avg_height * 0.2
    return letter_spacing, line_spacing
