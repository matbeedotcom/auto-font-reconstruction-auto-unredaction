from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class FontRegistryEntry:
    family_name: str
    style_variant: str
    weight: str
    width: str
    file_path: Optional[str] = None


class FontRegistry:
    def __init__(self, entries: Iterable[FontRegistryEntry]):
        self._entries = list(entries)

    @classmethod
    def from_font_db(cls, font_db: Iterable[str] | Dict[str, str]) -> "FontRegistry":
        entries: List[FontRegistryEntry] = []
        if isinstance(font_db, dict):
            for family, path in font_db.items():
                entries.append(
                    FontRegistryEntry(
                        family_name=family,
                        style_variant="regular",
                        weight="normal",
                        width="normal",
                        file_path=path,
                    )
                )
        else:
            for family in font_db:
                entries.append(
                    FontRegistryEntry(
                        family_name=family,
                        style_variant="regular",
                        weight="normal",
                        width="normal",
                        file_path=None,
                    )
                )
        return cls(entries)

    def families(self) -> List[str]:
        return [entry.family_name for entry in self._entries]

    def resolve_path(self, family_name: str) -> Optional[str]:
        for entry in self._entries:
            if entry.family_name == family_name:
                return entry.file_path
        return None
