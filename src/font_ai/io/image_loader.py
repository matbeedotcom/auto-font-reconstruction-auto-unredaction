from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
from PIL import Image

from font_ai.errors import ImageError


def _to_numpy(image: object) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    if isinstance(image, Image.Image):
        return np.array(image)
    raise ValueError("Unsupported image type; expected numpy array or PIL Image.")


def validate_image(image: object) -> np.ndarray:
    array = _to_numpy(image)
    if array.size == 0:
        raise ValueError("Image array is empty.")
    if array.ndim not in (2, 3):
        raise ValueError("Image array must be 2D or 3D.")
    if array.ndim == 3 and array.shape[2] not in (1, 3, 4):
        raise ValueError("Image array must have 1, 3, or 4 channels.")
    return array


def validate_batch_images(
    images: Iterable[Tuple[str, object]],
) -> List[Tuple[str, Optional[np.ndarray], Optional[str]]]:
    validated: List[Tuple[str, Optional[np.ndarray], Optional[str]]] = []
    for image_id, image in images:
        try:
            validated.append((image_id, validate_image(image), None))
        except Exception as exc:  # noqa: BLE001 - report per-image failure
            error = ImageError(code="invalid_image", message=str(exc)).to_string()
            validated.append((image_id, None, error))
    return validated
