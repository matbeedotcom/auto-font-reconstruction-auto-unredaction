from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def render_text_candidate(
    text: str,
    font_path: Optional[str],
    size: float,
    canvas_size: tuple[int, int] = (2000, 500),
) -> np.ndarray:
    img = Image.new("RGB", canvas_size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    if font_path:
        try:
            font = ImageFont.truetype(font_path, int(size))
        except OSError:
            font = ImageFont.load_default()
    else:
        font = ImageFont.load_default()
    draw.text((0, 0), text, font=font, fill=(0, 0, 0))
    return np.array(img)
