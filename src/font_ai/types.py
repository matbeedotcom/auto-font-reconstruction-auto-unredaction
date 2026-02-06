from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass(frozen=True)
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def to_tuple(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True)
class StyleAttributes:
    bold: bool
    italic: bool
    serif: bool


@dataclass(frozen=True)
class LayoutAttributes:
    letter_spacing: float
    line_spacing: float


@dataclass(frozen=True)
class ReconstructionResult:
    text: str
    font_family: str
    font_size: float
    style: StyleAttributes
    layout: LayoutAttributes
    baseline: float
    similarity_score: float
    bbox: BoundingBox

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SingleImageResponse:
    image_id: str
    results: List[ReconstructionResult] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "image_id": self.image_id,
            "results": [result.to_dict() for result in self.results],
            "error": self.error,
        }


@dataclass(frozen=True)
class BatchImageResponse:
    results: List[SingleImageResponse] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"results": [result.to_dict() for result in self.results]}
