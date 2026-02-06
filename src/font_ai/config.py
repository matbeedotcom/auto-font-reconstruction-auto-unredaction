from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    min_box_size: int = 8
    max_candidates: int = 5
    similarity_threshold: float = 0.75
    glyph_size: int = 32
