from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ImageError:
    code: str
    message: str
    detail: Optional[str] = None

    def to_string(self) -> str:
        if self.detail:
            return f"{self.code}: {self.message} ({self.detail})"
        return f"{self.code}: {self.message}"
