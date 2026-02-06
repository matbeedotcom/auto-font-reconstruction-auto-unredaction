#!/usr/bin/env python3
"""
Redaction analyzer that detects redactions and estimates character counts
based on dynamically detected font metrics.
"""

import fitz  # pymupdf
import cv2
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


# Standard Type1 font metrics (character widths as fraction of em-size)
# These are the Adobe standard widths for common characters
STANDARD_FONT_METRICS = {
    "Times-Roman": {
        "avg_width": 0.44,  # Average character width as fraction of font size
        "char_widths": {
            'a': 0.444, 'b': 0.500, 'c': 0.444, 'd': 0.500, 'e': 0.444,
            'f': 0.333, 'g': 0.500, 'h': 0.500, 'i': 0.278, 'j': 0.278,
            'k': 0.500, 'l': 0.278, 'm': 0.778, 'n': 0.500, 'o': 0.500,
            'p': 0.500, 'q': 0.500, 'r': 0.333, 's': 0.389, 't': 0.278,
            'u': 0.500, 'v': 0.500, 'w': 0.722, 'x': 0.500, 'y': 0.500,
            'z': 0.444, 'A': 0.722, 'B': 0.667, 'C': 0.667, 'D': 0.722,
            'E': 0.611, 'F': 0.556, 'G': 0.722, 'H': 0.722, 'I': 0.333,
            'J': 0.389, 'K': 0.722, 'L': 0.611, 'M': 0.889, 'N': 0.722,
            'O': 0.722, 'P': 0.556, 'Q': 0.722, 'R': 0.667, 'S': 0.556,
            'T': 0.611, 'U': 0.722, 'V': 0.722, 'W': 0.944, 'X': 0.722,
            'Y': 0.722, 'Z': 0.611, ' ': 0.250, '.': 0.250, ',': 0.250,
            '-': 0.333, '@': 0.921, '0': 0.500, '1': 0.500, '2': 0.500,
            '3': 0.500, '4': 0.500, '5': 0.500, '6': 0.500, '7': 0.500,
            '8': 0.500, '9': 0.500,
        }
    },
    "Helvetica": {
        "avg_width": 0.52,
        "char_widths": {
            'a': 0.556, 'b': 0.556, 'c': 0.500, 'd': 0.556, 'e': 0.556,
            'f': 0.278, 'g': 0.556, 'h': 0.556, 'i': 0.222, 'j': 0.222,
            'k': 0.500, 'l': 0.222, 'm': 0.833, 'n': 0.556, 'o': 0.556,
            'p': 0.556, 'q': 0.556, 'r': 0.333, 's': 0.500, 't': 0.278,
            'u': 0.556, 'v': 0.500, 'w': 0.722, 'x': 0.500, 'y': 0.500,
            'z': 0.500, 'A': 0.667, 'B': 0.667, 'C': 0.722, 'D': 0.722,
            'E': 0.667, 'F': 0.611, 'G': 0.778, 'H': 0.722, 'I': 0.278,
            'J': 0.500, 'K': 0.667, 'L': 0.556, 'M': 0.833, 'N': 0.722,
            'O': 0.778, 'P': 0.667, 'Q': 0.778, 'R': 0.722, 'S': 0.667,
            'T': 0.611, 'U': 0.722, 'V': 0.667, 'W': 0.944, 'X': 0.667,
            'Y': 0.667, 'Z': 0.611, ' ': 0.278, '.': 0.278, ',': 0.278,
            '-': 0.333, '@': 1.015, '0': 0.556, '1': 0.556, '2': 0.556,
            '3': 0.556, '4': 0.556, '5': 0.556, '6': 0.556, '7': 0.556,
            '8': 0.556, '9': 0.556,
        }
    },
    "Courier": {
        "avg_width": 0.60,  # Monospace
        "char_widths": {c: 0.600 for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,-@"}
    }
}

# Map common font name variations to standard names
FONT_NAME_MAP = {
    "times": "Times-Roman",
    "times-roman": "Times-Roman",
    "timesnewroman": "Times-Roman",
    "times new roman": "Times-Roman",
    "helvetica": "Helvetica",
    "arial": "Helvetica",  # Similar metrics
    "courier": "Courier",
    "courier new": "Courier",
}


@dataclass
class FontInfo:
    """Information about a detected font."""
    name: str
    base_font: str
    size: float
    avg_char_width: float  # In PDF points
    char_widths: dict[str, float]  # Character -> width in points


@dataclass
class Redaction:
    """A detected redaction region."""
    rect: tuple[float, float, float, float]  # x0, y0, x1, y1
    width: float
    height: float
    page: int
    context_before: str
    context_after: str
    estimated_chars_min: int
    estimated_chars_max: int
    estimated_chars_avg: int
    nearby_font: Optional[FontInfo]


class RedactionAnalyzer:
    """Analyzes PDFs to detect redactions and estimate redacted content."""

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path
        self.doc = fitz.open(pdf_path)
        self._font_cache: dict[int, list[FontInfo]] = {}

    def close(self):
        self.doc.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def get_fonts(self, page_num: int = 0) -> list[FontInfo]:
        """Extract font information from a page."""
        if page_num in self._font_cache:
            return self._font_cache[page_num]

        page = self.doc[page_num]
        fonts = []

        # Get text with font details to find actual sizes used
        text_dict = page.get_text("dict")
        font_sizes: dict[str, list[float]] = {}

        for block in text_dict.get("blocks", []):
            if block.get("type") == 0:
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        font_name = span.get("font", "unknown")
                        size = span.get("size", 12.0)
                        if font_name not in font_sizes:
                            font_sizes[font_name] = []
                        font_sizes[font_name].append(size)

        # Get font metadata
        page_fonts = page.get_fonts(full=True)

        for font_data in page_fonts:
            xref, ext, ftype, basefont, name, encoding, _ = font_data

            # Get average size for this font
            sizes = font_sizes.get(name, font_sizes.get(basefont, [12.0]))
            avg_size = sum(sizes) / len(sizes) if sizes else 12.0

            # Get metrics
            metrics = self._get_font_metrics(basefont, name)
            avg_width = metrics["avg_width"] * avg_size
            char_widths = {
                c: w * avg_size
                for c, w in metrics["char_widths"].items()
            }

            fonts.append(FontInfo(
                name=name,
                base_font=basefont,
                size=avg_size,
                avg_char_width=avg_width,
                char_widths=char_widths
            ))

        self._font_cache[page_num] = fonts
        return fonts

    def _get_font_metrics(self, basefont: str, name: str) -> dict:
        """Get font metrics, using standard metrics or extracting from embedded font."""
        # Normalize font name
        font_key = basefont.lower().replace("-", "").replace(" ", "")

        # Check standard fonts
        for key, standard_name in FONT_NAME_MAP.items():
            if key.replace("-", "").replace(" ", "") in font_key:
                return STANDARD_FONT_METRICS[standard_name]

        # Try to extract from embedded font
        metrics = self._extract_embedded_font_metrics(name)
        if metrics:
            return metrics

        # Default to Times-Roman metrics
        return STANDARD_FONT_METRICS["Times-Roman"]

    def _extract_embedded_font_metrics(self, font_name: str) -> Optional[dict]:
        """Try to extract metrics from an embedded font."""
        try:
            from fontTools.ttLib import TTFont
            from io import BytesIO

            # Find the font in the document
            for page in self.doc:
                for font in page.get_fonts(full=True):
                    if font[4] == font_name:
                        xref = font[0]
                        font_data = self.doc.extract_font(xref)
                        if font_data and font_data[3]:  # Has content
                            content = font_data[3]
                            try:
                                tt = TTFont(BytesIO(content))
                                return self._parse_ttfont_metrics(tt)
                            except:
                                pass
        except ImportError:
            pass
        return None

    def _parse_ttfont_metrics(self, tt) -> dict:
        """Parse metrics from a TrueType/OpenType font."""
        try:
            cmap = tt.getBestCmap()
            hmtx = tt['hmtx']
            units_per_em = tt['head'].unitsPerEm

            char_widths = {}
            total_width = 0
            count = 0

            for char_code, glyph_name in cmap.items():
                if 32 <= char_code < 127:  # ASCII printable
                    char = chr(char_code)
                    width, _ = hmtx[glyph_name]
                    normalized_width = width / units_per_em
                    char_widths[char] = normalized_width
                    total_width += normalized_width
                    count += 1

            avg_width = total_width / count if count > 0 else 0.5

            return {
                "avg_width": avg_width,
                "char_widths": char_widths
            }
        except:
            return None

    def detect_redactions_image(self, page_num: int = 0) -> list[dict]:
        """Detect redactions using image-based analysis."""
        page = self.doc[page_num]

        # Render at 2x for better detection
        mat = fitz.Matrix(2, 2)
        pix = page.get_pixmap(matrix=mat)

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )

        if pix.n == 4:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        elif pix.n == 3:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        redactions = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)

            if w * h < 100:
                continue

            contour_area = cv2.contourArea(contour)
            if contour_area < 0.7 * w * h:
                continue

            # Convert to PDF coordinates
            pdf_x = x / 2
            pdf_y = y / 2
            pdf_w = w / 2
            pdf_h = h / 2

            redactions.append({
                "rect": (pdf_x, pdf_y, pdf_x + pdf_w, pdf_y + pdf_h),
                "width": pdf_w,
                "height": pdf_h,
                "page": page_num
            })

        return redactions

    def get_context(self, page_num: int, rect: tuple) -> tuple[str, str]:
        """Get text context before and after a redaction."""
        page = self.doc[page_num]
        text_dict = page.get_text("dict")

        rx0, ry0, rx1, ry1 = rect
        before_parts = []
        after_parts = []

        for block in text_dict.get("blocks", []):
            if block.get("type") == 0:
                for line in block.get("lines", []):
                    line_rect = fitz.Rect(line["bbox"])

                    # Same line (within 15pt vertical tolerance)
                    if abs(line_rect.y0 - ry0) < 15:
                        for span in line.get("spans", []):
                            span_rect = fitz.Rect(span["bbox"])
                            text = span.get("text", "").strip()

                            if span_rect.x1 < rx0 - 2:
                                before_parts.append((span_rect.x1, text))
                            elif span_rect.x0 > rx1 + 2:
                                after_parts.append((span_rect.x0, text))

        before_parts.sort(key=lambda x: x[0])
        after_parts.sort(key=lambda x: x[0])

        before = " ".join(t for _, t in before_parts[-5:])
        after = " ".join(t for _, t in after_parts[:5])

        return before, after

    def get_nearby_font(self, page_num: int, rect: tuple) -> Optional[FontInfo]:
        """Find the font used near a redaction."""
        page = self.doc[page_num]
        text_dict = page.get_text("dict")

        rx0, ry0, rx1, ry1 = rect

        for block in text_dict.get("blocks", []):
            if block.get("type") == 0:
                for line in block.get("lines", []):
                    line_rect = fitz.Rect(line["bbox"])

                    if abs(line_rect.y0 - ry0) < 15:
                        for span in line.get("spans", []):
                            font_name = span.get("font", "")
                            font_size = span.get("size", 12.0)

                            metrics = self._get_font_metrics(font_name, font_name)
                            return FontInfo(
                                name=font_name,
                                base_font=font_name,
                                size=font_size,
                                avg_char_width=metrics["avg_width"] * font_size,
                                char_widths={
                                    c: w * font_size
                                    for c, w in metrics["char_widths"].items()
                                }
                            )

        # Return first font on page as fallback
        fonts = self.get_fonts(page_num)
        return fonts[0] if fonts else None

    def estimate_char_count(self, width: float, font: FontInfo) -> tuple[int, int, int]:
        """
        Estimate the number of characters that fit in a given width.
        Returns (min, max, average) estimates.
        """
        if not font:
            # Rough estimate without font info
            avg = int(width / 6)  # ~6pt per char at 12pt
            return max(1, avg - 2), avg + 2, avg

        char_widths = list(font.char_widths.values())
        if not char_widths:
            avg = int(width / font.avg_char_width)
            return max(1, avg - 2), avg + 2, avg

        min_char_width = min(char_widths)  # Narrowest char (usually 'i' or 'l')
        max_char_width = max(char_widths)  # Widest char (usually 'W' or 'M')
        avg_char_width = font.avg_char_width

        # Calculate estimates
        max_chars = int(width / min_char_width) if min_char_width > 0 else 20
        min_chars = int(width / max_char_width) if max_char_width > 0 else 1
        avg_chars = int(width / avg_char_width) if avg_char_width > 0 else 5

        return max(1, min_chars), max_chars, avg_chars

    def analyze(self, page_num: int = 0) -> list[Redaction]:
        """
        Full analysis: detect redactions and estimate character counts.
        """
        raw_redactions = self.detect_redactions_image(page_num)

        # Sort by position (top to bottom, left to right)
        raw_redactions.sort(key=lambda r: (r["rect"][1], r["rect"][0]))

        results = []
        for raw in raw_redactions:
            rect = raw["rect"]
            width = raw["width"]
            height = raw["height"]

            context_before, context_after = self.get_context(page_num, rect)
            font = self.get_nearby_font(page_num, rect)
            min_chars, max_chars, avg_chars = self.estimate_char_count(width, font)

            results.append(Redaction(
                rect=rect,
                width=width,
                height=height,
                page=page_num,
                context_before=context_before,
                context_after=context_after,
                estimated_chars_min=min_chars,
                estimated_chars_max=max_chars,
                estimated_chars_avg=avg_chars,
                nearby_font=font
            ))

        return results

    def check_text_fits(self, text: str, width: float, font: FontInfo) -> tuple[bool, float]:
        """
        Check if a specific text string fits within the given width.
        Returns (fits, actual_width).
        """
        total_width = 0
        for char in text:
            char_width = font.char_widths.get(char, font.avg_char_width)
            total_width += char_width

        return total_width <= width, total_width

    def suggest_candidates(self, redaction: Redaction, candidates: list[str]) -> list[tuple[str, float, bool]]:
        """
        Check which candidate strings could fit in a redaction.
        Returns list of (candidate, width, fits) sorted by likelihood.
        """
        if not redaction.nearby_font:
            return [(c, 0, True) for c in candidates]

        results = []
        for candidate in candidates:
            fits, width = self.check_text_fits(
                candidate,
                redaction.width,
                redaction.nearby_font
            )
            # Score based on how well it fills the space
            fill_ratio = width / redaction.width if redaction.width > 0 else 0
            results.append((candidate, width, fits, fill_ratio))

        # Sort by how close to perfect fit (0.85-1.0 is ideal)
        results.sort(key=lambda x: abs(x[3] - 0.92))

        return [(r[0], r[1], r[2]) for r in results]


def main():
    import sys

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "EFTA00037366.pdf"

    print(f"Analyzing: {pdf_path}")
    print("=" * 80)

    with RedactionAnalyzer(pdf_path) as analyzer:
        # Get font info
        print("\n[1] Detected Fonts:")
        fonts = analyzer.get_fonts(0)
        for font in fonts:
            print(f"    {font.name} ({font.base_font})")
            print(f"      Size: {font.size:.1f}pt, Avg char width: {font.avg_char_width:.2f}pt")

        # Analyze redactions
        print("\n[2] Redaction Analysis:")
        redactions = analyzer.analyze(0)

        print(f"\n    Found {len(redactions)} redactions:\n")

        for i, r in enumerate(redactions, 1):
            print(f"    {i:2d}. Position: ({r.rect[0]:.0f}, {r.rect[1]:.0f})")
            print(f"        Size: {r.width:.0f} x {r.height:.0f} pts")

            if r.nearby_font:
                print(f"        Font: {r.nearby_font.name} @ {r.nearby_font.size:.1f}pt")

            print(f"        Est. characters: {r.estimated_chars_min}-{r.estimated_chars_max} "
                  f"(avg: {r.estimated_chars_avg})")

            if r.context_before or r.context_after:
                before = r.context_before[-40:] if r.context_before else ""
                after = r.context_after[:40] if r.context_after else ""
                print(f"        Context: \"{before}\" [REDACTED] \"{after}\"")

            print()

    print("=" * 80)
    print("Analysis complete.")


if __name__ == "__main__":
    main()
