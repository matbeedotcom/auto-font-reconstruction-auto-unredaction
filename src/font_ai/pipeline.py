from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np

from font_ai.config import PipelineConfig
from font_ai.errors import ImageError
from font_ai.io.image_loader import validate_batch_images, validate_image
from font_ai.layout.baseline import estimate_baseline
from font_ai.layout.spacing import estimate_spacing
from font_ai.layout.sizing import estimate_font_size
from font_ai.logging import get_logger
from font_ai.models.font_classifier import FontClassifier
from font_ai.models.glyph_embedder import GlyphEmbedder
from font_ai.models.ocr_model import OCRModel
from font_ai.models.similarity import SimilarityModel
from font_ai.models.style_nets import StyleNets
from font_ai.models.text_detector import TextDetector
from font_ai.registry.font_registry import FontRegistry
from font_ai.renderer.font_renderer import render_text_candidate
from font_ai.types import (
    BatchImageResponse,
    BoundingBox,
    LayoutAttributes,
    ReconstructionResult,
    SingleImageResponse,
)


class FontReconstructionPipeline:
    def __init__(self, font_db: Iterable[str], config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self.detector = TextDetector(min_box_size=self.config.min_box_size)
        self.ocr = OCRModel()
        self.font_clf = FontClassifier()
        self.embedder = GlyphEmbedder()
        self.style_nets = StyleNets()
        self.similarity = SimilarityModel()
        self.registry = FontRegistry.from_font_db(font_db)
        self.logger = get_logger(__name__)

    def run(self, image: object, image_id: str = "image") -> List[ReconstructionResult]:
        array = validate_image(image)
        return self._run_array(array, image_id=image_id)

    def run_batch(
        self, images: Iterable[Tuple[str, object]]
    ) -> BatchImageResponse:
        responses: List[SingleImageResponse] = []
        for image_id, array, error in validate_batch_images(images):
            if error:
                responses.append(SingleImageResponse(image_id=image_id, error=error))
                continue
            try:
                results = self._run_array(array, image_id=image_id)
                responses.append(
                    SingleImageResponse(image_id=image_id, results=results)
                )
            except Exception as exc:  # noqa: BLE001 - report per-image failure
                error = ImageError(code="pipeline_error", message=str(exc)).to_string()
                responses.append(SingleImageResponse(image_id=image_id, error=error))
        return BatchImageResponse(results=responses)

    def _run_array(
        self, array: np.ndarray, image_id: str = "image"
    ) -> List[ReconstructionResult]:
        del image_id
        boxes = self.detector.detect(array)
        if not boxes:
            return []

        results: List[ReconstructionResult] = []
        for box in boxes:
            crop = self._crop(array, box)
            text_data = self.ocr.recognize(array, box)
            glyphs = text_data["glyph_images"]

            if not text_data["text"]:
                continue

            style = self.style_nets.analyze(glyphs)
            candidate_fonts = self.font_clf.predict(
                glyphs, self.registry.families(), self.config.max_candidates
            )
            best_font = self._embedding_match(glyphs, candidate_fonts)
            font_size = estimate_font_size(glyphs)
            baseline = estimate_baseline(box.height())
            letter_spacing, line_spacing = estimate_spacing(glyphs)
            layout = LayoutAttributes(
                letter_spacing=letter_spacing, line_spacing=line_spacing
            )

            font_path = self.registry.resolve_path(best_font)
            rendered = render_text_candidate(text_data["text"], font_path, font_size)
            similarity_score = self.similarity.compare(crop, rendered)

            results.append(
                ReconstructionResult(
                    text=text_data["text"],
                    font_family=best_font,
                    font_size=font_size,
                    style=style,
                    layout=layout,
                    baseline=baseline,
                    similarity_score=similarity_score,
                    bbox=box,
                )
            )

        return results

    def _crop(self, img: np.ndarray, box: BoundingBox) -> np.ndarray:
        x1, y1, x2, y2 = map(int, box.to_tuple())
        return img[y1:y2, x1:x2]

    def _embedding_match(
        self, glyphs: list[np.ndarray], candidate_fonts: Iterable[str]
    ) -> str:
        obs_emb = self.embedder.embed_batch(glyphs)
        best_score = float("-inf")
        best_font = ""
        for font in candidate_fonts:
            ref_emb = self.embedder.embed_reference(font)
            score = float((obs_emb * ref_emb).sum())
            if score > best_score:
                best_score = score
                best_font = font
        return best_font
