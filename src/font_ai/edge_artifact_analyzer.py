#!/usr/bin/env python3
"""
Edge Artifact Analyzer for Redaction Recovery

Analyzes anti-aliasing artifacts at the edges of redaction boxes to infer
what characters may have been partially visible before redaction.

When text is redacted with a black box overlay, anti-aliasing can cause
"bleeding" where partial character pixels blend with the redaction edge,
leaving detectable patterns.

Usage:
    from font_ai.edge_artifact_analyzer import EdgeArtifactAnalyzer

    analyzer = EdgeArtifactAnalyzer()
    results = analyzer.analyze_all_redactions("document.pdf")

    for r in results:
        if r['has_artifacts']:
            print(f"Redaction at {r['rect']}")
            print(f"  First char candidates: {r['first_char_candidates']}")
            print(f"  Last char candidates: {r['last_char_candidates']}")
"""

import fitz
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import io
import os


@dataclass
class EdgeArtifact:
    """An artifact detected at a redaction edge."""
    position: str  # 'left', 'right', 'top', 'bottom'
    x: int
    y: int
    pattern: np.ndarray  # The grayscale edge pattern
    strength: float  # How strong the artifact signal is


@dataclass
class CharacterMatch:
    """A potential character match for an edge artifact."""
    char: str
    confidence: float
    edge_position: str  # Which edge of the character matches
    correlation: float


class EdgeArtifactAnalyzer:
    """
    Analyzes redaction edge artifacts to infer hidden characters.
    """

    def __init__(self, font_path: Optional[str] = None, font_size: int = 48):
        """
        Initialize with a font for generating reference patterns.

        Args:
            font_path: Path to TTF/OTF font file. If None, uses default.
            font_size: Size for rendering reference characters (larger = more detail)
        """
        self.font_size = font_size
        self.font_path = font_path
        self._reference_patterns: dict[str, dict] = {}

        # Load font
        if font_path and Path(font_path).exists():
            self.font = ImageFont.truetype(font_path, font_size)
        else:
            # Try to load Times New Roman or fall back to default
            try:
                self.font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", font_size)
            except:
                try:
                    self.font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", font_size)
                except:
                    self.font = ImageFont.load_default()

    def generate_reference_patterns(self, characters: str = None) -> dict[str, dict]:
        """
        Generate edge patterns for reference characters.

        Returns dict mapping char -> {left, right, top, bottom} edge patterns
        """
        if characters is None:
            # Common characters that appear in names/emails
            characters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789@.-_"

        patterns = {}

        for char in characters:
            patterns[char] = self._render_char_edges(char)

        self._reference_patterns = patterns
        return patterns

    def _render_char_edges(self, char: str) -> dict[str, np.ndarray]:
        """Render a character and extract its edge patterns."""
        # Create image with padding
        padding = 20
        size = self.font_size + padding * 2

        # Render character on white background
        img = Image.new('L', (size, size), color=255)
        draw = ImageDraw.Draw(img)

        # Get character bounding box
        bbox = draw.textbbox((padding, padding), char, font=self.font)
        draw.text((padding, padding), char, font=self.font, fill=0)

        img_array = np.array(img)

        # Find actual character bounds (non-white pixels)
        non_white = np.where(img_array < 250)
        if len(non_white[0]) == 0:
            return {"left": np.array([]), "right": np.array([]),
                    "top": np.array([]), "bottom": np.array([]),
                    "bbox": (0, 0, 0, 0)}

        y_min, y_max = non_white[0].min(), non_white[0].max()
        x_min, x_max = non_white[1].min(), non_white[1].max()

        # Extract edge columns/rows (the anti-aliased edges)
        # Left edge: first few columns from x_min
        left_edge = img_array[y_min:y_max+1, max(0, x_min-3):x_min+3]

        # Right edge: last few columns to x_max
        right_edge = img_array[y_min:y_max+1, x_max-3:min(size, x_max+4)]

        # Top edge: first few rows from y_min
        top_edge = img_array[max(0, y_min-3):y_min+3, x_min:x_max+1]

        # Bottom edge: last few rows to y_max
        bottom_edge = img_array[y_max-3:min(size, y_max+4), x_min:x_max+1]

        # Normalize to 0-1 range and invert (so character pixels are high)
        def normalize(arr):
            if arr.size == 0:
                return arr
            arr = 1.0 - (arr.astype(float) / 255.0)
            return arr

        return {
            "left": normalize(left_edge),
            "right": normalize(right_edge),
            "top": normalize(top_edge),
            "bottom": normalize(bottom_edge),
            "bbox": (x_min, y_min, x_max, y_max),
            "width": x_max - x_min,
            "height": y_max - y_min
        }

    def extract_redaction_edges(self,
                                 pdf_path: str,
                                 page_num: int = 0,
                                 redaction_rect: tuple = None,
                                 zoom: float = 8.0) -> dict[str, np.ndarray]:
        """
        Extract high-resolution edge images from a redaction.

        Args:
            pdf_path: Path to PDF
            page_num: Page number
            redaction_rect: (x0, y0, x1, y1) in PDF coordinates
            zoom: Zoom factor for high-res extraction

        Returns:
            Dict with 'left', 'right', 'top', 'bottom' edge arrays
        """
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        if redaction_rect is None:
            doc.close()
            raise ValueError("Must specify redaction_rect")

        x0, y0, x1, y1 = redaction_rect

        # Add margin to capture edge artifacts
        margin = 5
        clip = fitz.Rect(x0 - margin, y0 - margin, x1 + margin, y1 + margin)

        # Render at high resolution
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, clip=clip)

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )

        # Convert to grayscale
        if pix.n >= 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img

        doc.close()

        # Find the black redaction region
        _, binary = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            return None

        # Get largest contour (the redaction)
        largest = max(contours, key=cv2.contourArea)
        rx, ry, rw, rh = cv2.boundingRect(largest)

        # Extract edge regions with extended context
        edge_width = int(zoom * 2)  # Pixels to extract at each edge

        edges = {
            "left": gray[ry:ry+rh, max(0, rx-edge_width):rx+edge_width],
            "right": gray[ry:ry+rh, rx+rw-edge_width:min(gray.shape[1], rx+rw+edge_width)],
            "top": gray[max(0, ry-edge_width):ry+edge_width, rx:rx+rw],
            "bottom": gray[ry+rh-edge_width:min(gray.shape[0], ry+rh+edge_width), rx:rx+rw],
            "full": gray,
            "redaction_bounds": (rx, ry, rw, rh)
        }

        return edges

    def analyze_edge_artifacts(self, edge_image: np.ndarray,
                                edge_type: str) -> list[EdgeArtifact]:
        """
        Analyze an edge image for anti-aliasing artifacts.

        Args:
            edge_image: Grayscale edge region
            edge_type: 'left', 'right', 'top', 'bottom'

        Returns:
            List of detected artifacts
        """
        if edge_image is None or edge_image.size == 0:
            return []

        artifacts = []

        # For left/right edges, scan vertically
        # For top/bottom edges, scan horizontally

        if edge_type in ['left', 'right']:
            # Find columns with gradient (anti-aliasing)
            for y in range(edge_image.shape[0]):
                row = edge_image[y, :]

                # Look for gradient patterns (not pure black or white)
                gradient = np.diff(row.astype(float))

                # Significant gradients indicate anti-aliasing
                gradient_strength = np.abs(gradient).max()

                if gradient_strength > 20:  # Threshold for artifact
                    # Check if there are intermediate gray values
                    gray_pixels = np.sum((row > 30) & (row < 225))

                    if gray_pixels > 0:
                        artifacts.append(EdgeArtifact(
                            position=edge_type,
                            x=0 if edge_type == 'left' else edge_image.shape[1],
                            y=y,
                            pattern=row,
                            strength=gradient_strength * gray_pixels
                        ))
        else:
            # For top/bottom, scan columns
            for x in range(edge_image.shape[1]):
                col = edge_image[:, x]
                gradient = np.diff(col.astype(float))
                gradient_strength = np.abs(gradient).max()

                if gradient_strength > 20:
                    gray_pixels = np.sum((col > 30) & (col < 225))

                    if gray_pixels > 0:
                        artifacts.append(EdgeArtifact(
                            position=edge_type,
                            x=x,
                            y=0 if edge_type == 'top' else edge_image.shape[0],
                            pattern=col,
                            strength=gradient_strength * gray_pixels
                        ))

        return artifacts

    def extract_artifact_signature(self, edge_image: np.ndarray,
                                    edge_type: str) -> np.ndarray:
        """
        Extract a normalized signature from an edge that can be compared
        to reference character patterns.
        """
        if edge_image is None or edge_image.size == 0:
            return np.array([])

        # Normalize to 0-1
        normalized = edge_image.astype(float) / 255.0

        # Invert so artifacts (gray areas) are positive
        # Black (0) -> 0, White (255) -> 0, Gray -> positive
        # We want to detect the transition zone

        if edge_type in ['left', 'right']:
            # For vertical edges, compute column profile
            # Find the transition column
            col_means = normalized.mean(axis=0)

            # The signature is the gradient profile
            signature = np.diff(col_means)

        else:
            # For horizontal edges, compute row profile
            row_means = normalized.mean(axis=1)
            signature = np.diff(row_means)

        return signature

    def match_character(self, artifact_signature: np.ndarray,
                        edge_type: str,
                        top_n: int = 5) -> list[CharacterMatch]:
        """
        Match an artifact signature against reference character patterns.
        """
        if not self._reference_patterns:
            self.generate_reference_patterns()

        matches = []

        # Map edge types: artifact on left edge means char's RIGHT side was cut
        char_edge_map = {
            'left': 'right',   # Left edge of redaction = right edge of char
            'right': 'left',   # Right edge of redaction = left edge of char
            'top': 'bottom',
            'bottom': 'top'
        }
        char_edge = char_edge_map[edge_type]

        for char, patterns in self._reference_patterns.items():
            ref_pattern = patterns.get(char_edge)

            if ref_pattern is None or ref_pattern.size == 0:
                continue

            # Compute correlation
            correlation = self._compute_pattern_correlation(
                artifact_signature, ref_pattern, edge_type
            )

            if correlation > 0.1:  # Minimum threshold
                matches.append(CharacterMatch(
                    char=char,
                    confidence=correlation,
                    edge_position=char_edge,
                    correlation=correlation
                ))

        # Sort by confidence
        matches.sort(key=lambda m: m.confidence, reverse=True)

        return matches[:top_n]

    def _compute_pattern_correlation(self, signature: np.ndarray,
                                      reference: np.ndarray,
                                      edge_type: str) -> float:
        """Compute correlation between artifact signature and reference pattern."""
        if signature.size == 0 or reference.size == 0:
            return 0.0

        # Extract 1D profile from reference
        if edge_type in ['left', 'right']:
            ref_profile = reference.mean(axis=0) if reference.ndim > 1 else reference
        else:
            ref_profile = reference.mean(axis=1) if reference.ndim > 1 else reference

        # Resample to same length
        if len(signature) != len(ref_profile):
            # Use linear interpolation
            x_sig = np.linspace(0, 1, len(signature))
            x_ref = np.linspace(0, 1, len(ref_profile))
            ref_resampled = np.interp(x_sig, x_ref, ref_profile)
        else:
            ref_resampled = ref_profile

        # Normalize
        sig_norm = signature - signature.mean()
        ref_norm = ref_resampled - ref_resampled.mean()

        sig_std = sig_norm.std()
        ref_std = ref_norm.std()

        if sig_std < 1e-6 or ref_std < 1e-6:
            return 0.0

        # Cross-correlation
        correlation = np.correlate(sig_norm / sig_std, ref_norm / ref_std, mode='valid')

        if correlation.size > 0:
            return float(np.max(correlation) / len(signature))

        return 0.0

    def analyze_redaction(self, pdf_path: str,
                          page_num: int,
                          redaction_rect: tuple,
                          zoom: float = 8.0) -> dict:
        """
        Full analysis of a single redaction.

        Returns dict with edge artifacts and character matches.
        """
        # Generate reference patterns if not done
        if not self._reference_patterns:
            self.generate_reference_patterns()

        # Extract edges
        edges = self.extract_redaction_edges(pdf_path, page_num, redaction_rect, zoom)

        if edges is None:
            return {"error": "Could not extract redaction edges"}

        results = {
            "redaction_rect": redaction_rect,
            "edges": {},
            "character_matches": {
                "left_edge": [],   # Characters that might be at left of redaction
                "right_edge": [],  # Characters that might be at right of redaction
            }
        }

        for edge_type in ['left', 'right']:
            edge_img = edges.get(edge_type)
            if edge_img is None:
                continue

            # Analyze artifacts
            artifacts = self.analyze_edge_artifacts(edge_img, edge_type)

            # Get signature
            signature = self.extract_artifact_signature(edge_img, edge_type)

            # Match characters
            matches = self.match_character(signature, edge_type)

            results["edges"][edge_type] = {
                "artifact_count": len(artifacts),
                "total_strength": sum(a.strength for a in artifacts),
                "has_artifacts": len(artifacts) > 0
            }

            if matches:
                results["character_matches"][f"{edge_type}_edge"] = [
                    {"char": m.char, "confidence": m.confidence}
                    for m in matches
                ]

        return results

    def save_debug_images(self, pdf_path: str, page_num: int,
                          redaction_rect: tuple, output_dir: str = "."):
        """Save debug images showing extracted edges and artifacts."""
        edges = self.extract_redaction_edges(pdf_path, page_num, redaction_rect, zoom=8.0)

        if edges is None:
            return

        output_path = Path(output_dir)

        # Save full region
        cv2.imwrite(str(output_path / "redaction_full.png"), edges["full"])

        # Save individual edges with enhancement
        for edge_type in ['left', 'right', 'top', 'bottom']:
            edge_img = edges.get(edge_type)
            if edge_img is not None and edge_img.size > 0:
                # Enhance contrast
                enhanced = cv2.equalizeHist(edge_img)
                cv2.imwrite(str(output_path / f"edge_{edge_type}.png"), edge_img)
                cv2.imwrite(str(output_path / f"edge_{edge_type}_enhanced.png"), enhanced)


    def analyze_all_redactions(self, pdf_path: str, page_num: int = 0,
                                zoom: float = 16.0,
                                save_debug: bool = False,
                                debug_dir: str = "debug_edges") -> list[dict]:
        """
        Analyze all redactions in a PDF for edge artifacts.

        Returns list of dicts with:
        - rect: redaction bounding box
        - width, height: dimensions in PDF points
        - context_before/after: surrounding text
        - estimated_chars_min: minimum chars that could fit (using widest chars)
        - estimated_chars_max: maximum chars that could fit (using narrowest chars)
        - estimated_chars_avg: average estimate based on typical char widths
        - has_artifacts: bool indicating if edge bleeding detected
        - artifact_strength: float (0-1) indicating artifact quality
        - edges: dict with left/right/top/bottom artifact info
        - first_char_candidates: list of (char, confidence) for first char (left edge)
        - last_char_candidates: list of (char, confidence) for last char (right edge)
        - ascender_candidates: list of (char, confidence) for chars with ascenders (top edge)
        - descender_candidates: list of (char, confidence) for chars with descenders (bottom edge)
        """
        from .redaction_analyzer import RedactionAnalyzer

        # Generate reference patterns
        if not self._reference_patterns:
            self.generate_reference_patterns()

        # Create debug directory if needed (PDF-specific)
        if save_debug:
            pdf_name = Path(pdf_path).stem
            debug_path = Path(debug_dir) / pdf_name
            debug_path.mkdir(parents=True, exist_ok=True)

        # Detect redactions
        with RedactionAnalyzer(pdf_path) as ra:
            redactions = ra.analyze(page_num)

        results = []
        redaction_idx = 0

        for redaction in redactions:
            redaction_idx += 1
            result = {
                "rect": redaction.rect,
                "width": redaction.width,
                "height": redaction.height,
                "context_before": redaction.context_before,
                "context_after": redaction.context_after,
                "estimated_chars_min": redaction.estimated_chars_min,
                "estimated_chars_max": redaction.estimated_chars_max,
                "estimated_chars_avg": redaction.estimated_chars_avg,
                "has_artifacts": False,
                "artifact_strength": 0.0,
                "edges": {
                    "left": {"has_artifacts": False, "strength": 0.0},
                    "right": {"has_artifacts": False, "strength": 0.0},
                    "top": {"has_artifacts": False, "strength": 0.0},
                    "bottom": {"has_artifacts": False, "strength": 0.0},
                },
                "first_char_candidates": [],      # Left edge -> first char's left side
                "last_char_candidates": [],       # Right edge -> last char's right side
                "ascender_candidates": [],        # Top edge -> chars with tall parts (b,d,f,h,k,l,t)
                "descender_candidates": [],       # Bottom edge -> chars with descenders (g,j,p,q,y)
            }

            # Skip very small redactions
            if redaction.width < 15 or redaction.height < 8:
                results.append(result)
                continue

            # Analyze all four edges
            edges_data = self.extract_all_edges(pdf_path, page_num, redaction.rect, zoom)

            if edges_data is None:
                results.append(result)
                continue

            # Save debug images if requested
            if save_debug:
                redaction_dir = debug_path / f"redaction_{redaction_idx:02d}"
                redaction_dir.mkdir(exist_ok=True)

                for edge_name, edge_img in edges_data.items():
                    if edge_img is not None and edge_img.size > 0:
                        # Raw edge
                        cv2.imwrite(str(redaction_dir / f"{edge_name}_raw.png"), edge_img)

                        # Enhanced (histogram equalization)
                        enhanced = cv2.equalizeHist(edge_img)
                        cv2.imwrite(str(redaction_dir / f"{edge_name}_enhanced.png"), enhanced)

                        # Normalized
                        normalized = cv2.normalize(edge_img, None, 0, 255, cv2.NORM_MINMAX)
                        cv2.imwrite(str(redaction_dir / f"{edge_name}_normalized.png"), normalized)

                        # Inverted (artifact highlighted)
                        inverted = 255 - normalized
                        cv2.imwrite(str(redaction_dir / f"{edge_name}_inverted.png"), inverted)

                # Render full redaction area with artifacts visible
                self._save_redaction_artifact_view(
                    pdf_path, page_num, redaction.rect, redaction_dir, zoom
                )

                # Save metadata
                with open(redaction_dir / "info.txt", "w") as f:
                    f.write(f"Redaction #{redaction_idx}\n")
                    f.write(f"Rect: {redaction.rect}\n")
                    f.write(f"Size: {redaction.width:.1f} x {redaction.height:.1f}\n")
                    f.write(f"Est. chars: {redaction.estimated_chars_min}-{redaction.estimated_chars_max}\n")
                    f.write(f"Context before: {redaction.context_before}\n")
                    f.write(f"Context after: {redaction.context_after}\n")

            # Analyze each edge
            for edge_type in ["left", "right", "top", "bottom"]:
                edge_img = edges_data.get(edge_type)
                if edge_img is None or edge_img.size == 0:
                    continue

                # Check for artifacts in this edge
                has_artifact, strength = self.detect_edge_artifact(edge_img, edge_type)
                result["edges"][edge_type]["has_artifacts"] = has_artifact
                result["edges"][edge_type]["strength"] = strength

                if has_artifact:
                    result["has_artifacts"] = True

                    # Match characters for this edge
                    matches = self.match_edge_to_characters(edge_img, edge_type)
                    result["edges"][edge_type]["candidates"] = matches

                    # Store in appropriate candidate list
                    if edge_type == "left":
                        result["first_char_candidates"] = matches[:5]
                    elif edge_type == "right":
                        result["last_char_candidates"] = matches[:5]
                    elif edge_type == "top":
                        result["ascender_candidates"] = matches[:5]
                    elif edge_type == "bottom":
                        result["descender_candidates"] = matches[:5]

            # Calculate overall strength
            strengths = [result["edges"][e]["strength"] for e in ["left", "right", "top", "bottom"]]
            result["artifact_strength"] = max(strengths)

            # Save character overlay visualization after analysis
            if save_debug and result["has_artifacts"]:
                redaction_dir = debug_path / f"redaction_{redaction_idx:02d}"
                self._save_character_overlay(
                    pdf_path, page_num, redaction, result, redaction_dir, zoom
                )

            results.append(result)

        return results

    def _save_redaction_artifact_view(self, pdf_path: str, page_num: int,
                                       redaction_rect: tuple, output_dir: Path,
                                       zoom: float = 24.0):
        """
        Save visualization of the redaction area with artifacts highlighted.
        Shows the redaction with inverted colors to reveal edge bleeding patterns.
        """
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        x0, y0, x1, y1 = redaction_rect
        margin = 15  # Context around redaction

        # Extract the full redaction area with context
        clip = fitz.Rect(x0 - margin, y0 - margin, x1 + margin, y1 + margin)
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, clip=clip)

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )

        if pix.n >= 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            color_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            gray = img
            color_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Save original view
        cv2.imwrite(str(output_dir / "redaction_context.png"), color_img)

        # Find redaction bounds in the image
        margin_px = int(margin * zoom)
        redaction_h = int((y1 - y0) * zoom)
        redaction_w = int((x1 - x0) * zoom)

        # The redaction should be approximately in the center
        ry0 = margin_px
        rx0 = margin_px
        ry1 = ry0 + redaction_h
        rx1 = rx0 + redaction_w

        # Clamp to image bounds
        ry0 = max(0, ry0)
        rx0 = max(0, rx0)
        ry1 = min(gray.shape[0], ry1)
        rx1 = min(gray.shape[1], rx1)

        # Create artifact view: invert just the redaction area
        artifact_view = gray.copy()
        redaction_area = artifact_view[ry0:ry1, rx0:rx1]
        artifact_view[ry0:ry1, rx0:rx1] = 255 - redaction_area

        cv2.imwrite(str(output_dir / "redaction_inverted.png"), artifact_view)

        # Create enhanced artifact view with better contrast
        enhanced = cv2.normalize(artifact_view, None, 0, 255, cv2.NORM_MINMAX)
        cv2.imwrite(str(output_dir / "redaction_enhanced.png"), enhanced)

        # Create a colored visualization showing artifact regions
        artifact_colored = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        # Highlight artifact edges in color
        # Red for detected artifacts (non-black, non-white in redaction boundary)
        for y in range(max(0, ry0-5), min(gray.shape[0], ry1+5)):
            for x in range(max(0, rx0-5), min(gray.shape[1], rx1+5)):
                val = gray[y, x]
                if 20 < val < 235:  # Intermediate value = potential artifact
                    artifact_colored[y, x] = [0, 0, 255]  # Red

        cv2.imwrite(str(output_dir / "redaction_artifacts_highlighted.png"), artifact_colored)

        # Artifact analysis: The redaction has a 9-patch pattern:
        # - Center: pure black (eliminate)
        # - Edges (L/R/T/B): gray AA zone (analyze for character artifacts)
        # - Corners: lighter gray
        #
        # Character artifacts show up as NON-UNIFORM deviations in the gray edge zone.
        # Box border AA is UNIFORM along each edge.

        # Step 1: Find the black box bounds
        _, black_mask = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        artifact_only = np.full_like(gray, 255)  # Start with white

        if contours:
            largest = max(contours, key=cv2.contourArea)
            box_x, box_y, box_w, box_h = cv2.boundingRect(largest)

            # Step 2: Extract the gray edge zones and analyze for non-uniformity
            edge_width = 12  # pixels of edge zone to analyze

            # For each edge, compute the expected uniform gradient,
            # then show only deviations from that expected pattern

            # LEFT edge
            left_zone = gray[box_y:box_y+box_h, max(0, box_x-edge_width):box_x+edge_width]
            if left_zone.size > 0:
                # Expected: each column should have uniform values (same gray level top to bottom)
                col_means = left_zone.mean(axis=0)  # Average down each column
                for local_y in range(left_zone.shape[0]):
                    for local_x in range(left_zone.shape[1]):
                        expected = col_means[local_x]
                        actual = left_zone[local_y, local_x]
                        deviation = abs(int(actual) - int(expected))
                        if deviation > 10:  # Non-uniform = character artifact
                            img_x = max(0, box_x - edge_width) + local_x
                            img_y = box_y + local_y
                            artifact_only[img_y, img_x] = gray[img_y, img_x]

            # RIGHT edge
            right_zone = gray[box_y:box_y+box_h, box_x+box_w-edge_width:min(gray.shape[1], box_x+box_w+edge_width)]
            if right_zone.size > 0:
                col_means = right_zone.mean(axis=0)
                for local_y in range(right_zone.shape[0]):
                    for local_x in range(right_zone.shape[1]):
                        expected = col_means[local_x]
                        actual = right_zone[local_y, local_x]
                        deviation = abs(int(actual) - int(expected))
                        if deviation > 10:
                            img_x = box_x + box_w - edge_width + local_x
                            img_y = box_y + local_y
                            if 0 <= img_x < gray.shape[1]:
                                artifact_only[img_y, img_x] = gray[img_y, img_x]

            # TOP edge
            top_zone = gray[max(0, box_y-edge_width):box_y+edge_width, box_x:box_x+box_w]
            if top_zone.size > 0:
                # Expected: each row should have uniform values (same gray level left to right)
                row_means = top_zone.mean(axis=1)
                for local_y in range(top_zone.shape[0]):
                    for local_x in range(top_zone.shape[1]):
                        expected = row_means[local_y]
                        actual = top_zone[local_y, local_x]
                        deviation = abs(int(actual) - int(expected))
                        if deviation > 10:
                            img_x = box_x + local_x
                            img_y = max(0, box_y - edge_width) + local_y
                            artifact_only[img_y, img_x] = gray[img_y, img_x]

            # BOTTOM edge
            bottom_zone = gray[box_y+box_h-edge_width:min(gray.shape[0], box_y+box_h+edge_width), box_x:box_x+box_w]
            if bottom_zone.size > 0:
                row_means = bottom_zone.mean(axis=1)
                for local_y in range(bottom_zone.shape[0]):
                    for local_x in range(bottom_zone.shape[1]):
                        expected = row_means[local_y]
                        actual = bottom_zone[local_y, local_x]
                        deviation = abs(int(actual) - int(expected))
                        if deviation > 10:
                            img_x = box_x + local_x
                            img_y = box_y + box_h - edge_width + local_y
                            if 0 <= img_y < gray.shape[0]:
                                artifact_only[img_y, img_x] = gray[img_y, img_x]

        cv2.imwrite(str(output_dir / "artifacts_only.png"), artifact_only)

        # Create inverted version of artifacts-only (artifacts appear dark on white)
        artifacts_inverted = 255 - artifact_only
        # Enhance contrast on the artifacts
        artifacts_inverted = cv2.normalize(artifacts_inverted, None, 0, 255, cv2.NORM_MINMAX)
        cv2.imwrite(str(output_dir / "artifacts_only_inverted.png"), artifacts_inverted)

        # Create colored version highlighting artifacts on white background
        artifact_only_colored = cv2.cvtColor(artifact_only, cv2.COLOR_GRAY2BGR)
        for y in range(artifact_only.shape[0]):
            for x in range(artifact_only.shape[1]):
                val = artifact_only[y, x]
                if 15 < val < 245:  # Non-white, non-black = artifact
                    # Color by intensity - darker artifacts are more red
                    intensity = 255 - val
                    artifact_only_colored[y, x] = [0, 0, min(255, intensity * 2)]  # Red

        cv2.imwrite(str(output_dir / "artifacts_only_highlighted.png"), artifact_only_colored)

        doc.close()

    def _save_character_overlay(self, pdf_path: str, page_num: int,
                                 redaction, result: dict, output_dir: Path,
                                 zoom: float = 24.0):
        """
        Render the most likely characters overlaid on the redaction area.
        Uses the already-generated artifacts_only.png as the base.
        """
        # Load the artifacts_only image that was already generated
        artifacts_only_path = output_dir / "artifacts_only.png"
        if artifacts_only_path.exists():
            base_img = cv2.imread(str(artifacts_only_path))
            if base_img is None:
                base_img = np.full((200, 400, 3), 255, dtype=np.uint8)
        else:
            base_img = np.full((200, 400, 3), 255, dtype=np.uint8)

        # Calculate redaction position for text placement
        x0, y0, x1, y1 = redaction.rect
        margin = 15  # Should match _save_redaction_artifact_view margin
        redaction_h = int((y1 - y0) * zoom)
        redaction_w = int((x1 - x0) * zoom)
        margin_px = int(margin * zoom)

        rx0 = margin_px
        ry0 = margin_px
        rx1 = rx0 + redaction_w
        ry1 = ry0 + redaction_h

        # Get candidate characters
        first_chars = result.get("first_char_candidates", [])
        last_chars = result.get("last_char_candidates", [])

        # Build candidate string
        if first_chars and last_chars:
            first_char = first_chars[0][0]
            last_char = last_chars[0][0]
            est_chars = result.get("estimated_chars_avg", 5)

            if est_chars > 2:
                middle = "?" * (est_chars - 2)
                candidate_str = f"{first_char}{middle}{last_char}"
            else:
                candidate_str = f"{first_char}{last_char}"
        elif first_chars:
            candidate_str = first_chars[0][0] + "?" * (result.get("estimated_chars_avg", 3) - 1)
        elif last_chars:
            candidate_str = "?" * (result.get("estimated_chars_avg", 3) - 1) + last_chars[0][0]
        else:
            candidate_str = "?" * result.get("estimated_chars_avg", 3)

        # Create overlay with artifacts visible
        overlay_img = base_img.copy()

        # Render text using PIL for better font support
        overlay_pil = Image.fromarray(cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(overlay_pil)

        # Calculate font size based on redaction height
        font_size = max(12, int(redaction_h * 0.8))
        try:
            font = ImageFont.truetype(
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                font_size
            )
        except:
            font = self.font

        # Get text size and position
        bbox = draw.textbbox((0, 0), candidate_str, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]

        # Center text in redaction area
        text_x = rx0 + (redaction_w - text_w) // 2
        text_y = ry0 + (redaction_h - text_h) // 2 - bbox[1]

        # Draw text in red to show it's a guess
        draw.text((text_x, text_y), candidate_str, font=font, fill=(200, 0, 0))

        # Convert back to OpenCV
        overlay_img = cv2.cvtColor(np.array(overlay_pil), cv2.COLOR_RGB2BGR)

        # Add confidence annotation
        conf_text = f"Est: {candidate_str}"
        if first_chars:
            conf_text += f" | First: {first_chars[0][0]}({first_chars[0][1]:.0%})"
        if last_chars:
            conf_text += f" | Last: {last_chars[0][0]}({last_chars[0][1]:.0%})"

        cv2.putText(overlay_img, conf_text, (5, overlay_img.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)

        cv2.imwrite(str(output_dir / "candidate_overlay.png"), overlay_img)

        # Also create variations with top 3 candidates
        for i, (first_c, first_conf) in enumerate(first_chars[:3]):
            for j, (last_c, last_conf) in enumerate(last_chars[:3]):
                if i == 0 and j == 0:
                    continue  # Already saved as main

                var_img = base_img.copy()
                cv2.rectangle(var_img, (rx0, ry0), (rx1, ry1), (255, 255, 255), -1)

                est_chars = result.get("estimated_chars_avg", 5)
                if est_chars > 2:
                    var_str = f"{first_c}{'?' * (est_chars - 2)}{last_c}"
                else:
                    var_str = f"{first_c}{last_c}"

                var_pil = Image.fromarray(cv2.cvtColor(var_img, cv2.COLOR_BGR2RGB))
                var_draw = ImageDraw.Draw(var_pil)

                bbox = var_draw.textbbox((0, 0), var_str, font=font)
                text_w = bbox[2] - bbox[0]
                text_x = rx0 + (redaction_w - text_w) // 2
                text_y = ry0 + (redaction_h - text_h) // 2 - bbox[1]

                var_draw.text((text_x, text_y), var_str, font=font, fill=(150, 0, 150))

                var_img = cv2.cvtColor(np.array(var_pil), cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_dir / f"candidate_var_{i+1}_{j+1}.png"), var_img)

                if i >= 1 and j >= 1:  # Limit variations
                    break
            if i >= 1:
                break

    def extract_all_edges(self, pdf_path: str, page_num: int,
                          redaction_rect: tuple, zoom: float = 24.0) -> Optional[dict]:
        """
        Extract high-resolution images of all four edges of a redaction.

        Returns dict with 'left', 'right', 'top', 'bottom' edge arrays.
        """
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        x0, y0, x1, y1 = redaction_rect
        margin = 8  # Pixels of context outside redaction

        edges = {}

        # Left edge: from left of redaction into the redaction
        clip = fitz.Rect(x0 - margin, y0 - 2, x0 + 4, y1 + 2)
        edges["left"] = self._extract_edge_image(page, clip, zoom)

        # Right edge: from redaction into the right
        clip = fitz.Rect(x1 - 4, y0 - 2, x1 + margin, y1 + 2)
        edges["right"] = self._extract_edge_image(page, clip, zoom)

        # Top edge: from above redaction into the redaction
        clip = fitz.Rect(x0 - 2, y0 - margin, x1 + 2, y0 + 4)
        edges["top"] = self._extract_edge_image(page, clip, zoom)

        # Bottom edge: from redaction into below
        clip = fitz.Rect(x0 - 2, y1 - 4, x1 + 2, y1 + margin)
        edges["bottom"] = self._extract_edge_image(page, clip, zoom)

        doc.close()
        return edges

    def _extract_edge_image(self, page, clip: fitz.Rect, zoom: float) -> np.ndarray:
        """Extract a grayscale image from a page region."""
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, clip=clip)

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )

        if pix.n >= 3:
            return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return img

    def detect_edge_artifact(self, edge_image: np.ndarray,
                              edge_type: str) -> tuple[bool, float]:
        """
        Detect if an edge image contains character artifacts.

        Returns (has_artifact, strength).
        """
        if edge_image is None or edge_image.size == 0:
            return False, 0.0

        # For left/right edges, analyze columns
        # For top/bottom edges, analyze rows
        if edge_type in ["left", "right"]:
            means = edge_image.mean(axis=0)
        else:
            means = edge_image.mean(axis=1)

        # Find the transition zone (not pure black or white)
        transition = np.where((means > 30) & (means < 225))[0]

        if len(transition) < 2:
            return False, 0.0

        # Extract transition zone
        if edge_type in ["left", "right"]:
            zone = edge_image[:, transition[0]:transition[-1]+1]
        else:
            zone = edge_image[transition[0]:transition[-1]+1, :]

        if zone.size == 0:
            return False, 0.0

        # Check for non-uniform patterns (artifacts)
        # Uniform anti-aliasing has low variance across the perpendicular axis
        if edge_type in ["left", "right"]:
            # Check variance across rows
            row_stds = zone.std(axis=1)
            high_var_count = np.sum(row_stds > 15)
            strength = high_var_count / zone.shape[0]
        else:
            # Check variance across columns
            col_stds = zone.std(axis=0)
            high_var_count = np.sum(col_stds > 15)
            strength = high_var_count / zone.shape[1]

        has_artifact = strength > 0.1  # At least 10% of rows/cols have artifacts

        return has_artifact, strength

    def match_edge_to_characters(self, edge_image: np.ndarray,
                                  edge_type: str,
                                  top_n: int = 10) -> list[tuple[str, float]]:
        """
        Match an edge image against character patterns using deviation analysis.

        The key insight: character artifacts show up as DEVIATIONS from the
        uniform anti-aliasing gradient of the box edge. We extract this deviation
        pattern and match it against the expected deviation pattern each character
        would produce.

        Args:
            edge_image: The edge region image
            edge_type: 'left', 'right', 'top', or 'bottom'

        Returns:
            List of (character, confidence) tuples
        """
        if edge_image is None or edge_image.size == 0:
            return []

        # Step 1: Extract the deviation pattern from the edge
        # For left/right edges: deviation = how each row differs from column mean
        # For top/bottom edges: deviation = how each column differs from row mean

        if edge_type in ["left", "right"]:
            # Each column should be uniform (same value top to bottom)
            # Deviations indicate character shapes
            col_means = edge_image.mean(axis=0)
            deviation = np.zeros_like(edge_image, dtype=np.float32)
            for x in range(edge_image.shape[1]):
                deviation[:, x] = edge_image[:, x].astype(np.float32) - col_means[x]
        else:
            # Each row should be uniform (same value left to right)
            # Deviations indicate character shapes (ascenders/descenders)
            row_means = edge_image.mean(axis=1)
            deviation = np.zeros_like(edge_image, dtype=np.float32)
            for y in range(edge_image.shape[0]):
                deviation[y, :] = edge_image[y, :].astype(np.float32) - row_means[y]

        # Step 2: Find the transition zone where artifacts can exist
        if edge_type in ["left", "right"]:
            col_means_full = edge_image.mean(axis=0)
            transition = np.where((col_means_full > 20) & (col_means_full < 235))[0]
            if len(transition) == 0:
                return []
            artifact_deviation = deviation[:, transition[0]:transition[-1]+1]
        else:
            row_means_full = edge_image.mean(axis=1)
            transition = np.where((row_means_full > 20) & (row_means_full < 235))[0]
            if len(transition) == 0:
                return []
            artifact_deviation = deviation[transition[0]:transition[-1]+1, :]

        if artifact_deviation.size == 0:
            return []

        # Step 3: Convert deviation to a 1D profile for matching
        # This profile represents the "shape" of the character edge
        if edge_type in ["left", "right"]:
            # Profile along the height (vertical profile of character edge)
            # Use absolute deviation - we care about the magnitude of deviation
            deviation_profile = np.abs(artifact_deviation).max(axis=1)
        else:
            # Profile along the width (horizontal profile for ascenders/descenders)
            deviation_profile = np.abs(artifact_deviation).max(axis=0)

        # Normalize profile
        if deviation_profile.max() > 0:
            deviation_profile = deviation_profile / deviation_profile.max()

        # Step 4: Match against character deviation profiles
        # Characters to test based on edge type
        # Note: Redactions typically hide identifiable info (names) - prioritize capitals
        if edge_type == "top":
            # Ascender characters - tall letters that extend above x-height
            chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789bdfhklt"
        elif edge_type == "bottom":
            # Descender characters - letters that extend below baseline
            chars = "Qgjpqy"
        elif edge_type == "left":
            # First char - prioritize capitals (names start with capitals)
            chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        else:
            # Last char (right edge) - could be lowercase
            chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

        scores = []
        for char in chars:
            # Generate deviation profile for this character's edge
            char_profile = self._get_char_deviation_profile(char, edge_type)
            if char_profile is None or len(char_profile) == 0:
                continue

            # Compare profiles using correlation
            score = self._compare_deviation_profiles(deviation_profile, char_profile)
            if score > 0:
                scores.append((char, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]

    def _get_char_deviation_profile(self, char: str, edge_type: str) -> Optional[np.ndarray]:
        """
        Generate the expected deviation profile for a character's edge.

        For left/right edges: returns vertical profile of character edge shape
        For top/bottom edges: returns horizontal profile of ascender/descender
        """
        try:
            # Render character at reference size
            img = Image.new('L', (120, 140), color=255)
            draw = ImageDraw.Draw(img)
            draw.text((20, 20), char, font=self.font, fill=0)

            char_arr = np.array(img)

            # Find character bounds
            non_white = np.where(char_arr < 250)
            if len(non_white[0]) == 0:
                return None

            y_min, y_max = non_white[0].min(), non_white[0].max()
            x_min, x_max = non_white[1].min(), non_white[1].max()

            # Extract the edge profile based on edge type
            if edge_type == "left":
                # Vertical profile of left edge - how far left each row extends
                profile = []
                for y in range(y_min, y_max + 1):
                    row = char_arr[y, x_min:x_max+1]
                    dark_pixels = np.where(row < 200)[0]
                    if len(dark_pixels) > 0:
                        profile.append(dark_pixels[0])  # Distance to first dark pixel
                    else:
                        profile.append(x_max - x_min)  # No dark pixel = max distance
                profile = np.array(profile, dtype=np.float32)
                # Normalize: smaller distance = more deviation (character protrudes)
                if profile.max() > 0:
                    profile = 1.0 - (profile / profile.max())

            elif edge_type == "right":
                # Vertical profile of right edge - how far right each row extends
                profile = []
                for y in range(y_min, y_max + 1):
                    row = char_arr[y, x_min:x_max+1]
                    dark_pixels = np.where(row < 200)[0]
                    if len(dark_pixels) > 0:
                        profile.append(len(row) - dark_pixels[-1] - 1)  # Distance from last dark
                    else:
                        profile.append(x_max - x_min)
                profile = np.array(profile, dtype=np.float32)
                if profile.max() > 0:
                    profile = 1.0 - (profile / profile.max())

            elif edge_type == "top":
                # Horizontal profile of top edge - how high each column extends
                profile = []
                for x in range(x_min, x_max + 1):
                    col = char_arr[y_min:y_max+1, x]
                    dark_pixels = np.where(col < 200)[0]
                    if len(dark_pixels) > 0:
                        profile.append(dark_pixels[0])  # Distance to first dark pixel
                    else:
                        profile.append(y_max - y_min)
                profile = np.array(profile, dtype=np.float32)
                if profile.max() > 0:
                    profile = 1.0 - (profile / profile.max())

            elif edge_type == "bottom":
                # Horizontal profile of bottom edge - how low each column extends
                profile = []
                for x in range(x_min, x_max + 1):
                    col = char_arr[y_min:y_max+1, x]
                    dark_pixels = np.where(col < 200)[0]
                    if len(dark_pixels) > 0:
                        profile.append(len(col) - dark_pixels[-1] - 1)  # Distance from last dark
                    else:
                        profile.append(y_max - y_min)
                profile = np.array(profile, dtype=np.float32)
                if profile.max() > 0:
                    profile = 1.0 - (profile / profile.max())
            else:
                return None

            return profile

        except Exception:
            return None

    def _compare_deviation_profiles(self, observed: np.ndarray,
                                     expected: np.ndarray) -> float:
        """
        Compare observed deviation profile against expected character profile.

        Uses normalized cross-correlation to handle different lengths.
        """
        if len(observed) == 0 or len(expected) == 0:
            return 0.0

        # Resample to same length
        if len(observed) != len(expected):
            x_obs = np.linspace(0, 1, len(observed))
            x_exp = np.linspace(0, 1, len(expected))
            expected = np.interp(x_obs, x_exp, expected)

        # Normalize both profiles
        obs_mean = observed.mean()
        exp_mean = expected.mean()
        obs_std = observed.std()
        exp_std = expected.std()

        if obs_std < 1e-6 or exp_std < 1e-6:
            return 0.0

        obs_norm = (observed - obs_mean) / obs_std
        exp_norm = (expected - exp_mean) / exp_std

        # Normalized cross-correlation
        correlation = np.sum(obs_norm * exp_norm) / len(observed)

        # Convert to 0-1 score (correlation can be -1 to 1)
        score = (correlation + 1) / 2

        return float(score)

    def _match_char_edge_legacy(self, artifact: np.ndarray, char: str,
                          char_edge: str, edge_type: str) -> float:
        """Legacy template matching - kept for reference."""
        try:
            # Render character
            img = Image.new('L', (120, 140), color=255)
            draw = ImageDraw.Draw(img)
            draw.text((20, 20), char, font=self.font, fill=0)

            char_arr = np.array(img)

            # Find character bounds
            non_white = np.where(char_arr < 250)
            if len(non_white[0]) == 0:
                return 0.0

            y_min, y_max = non_white[0].min(), non_white[0].max()
            x_min, x_max = non_white[1].min(), non_white[1].max()

            # Extract the appropriate edge of the character
            edge_width = 8
            if char_edge == "left":
                char_slice = char_arr[y_min:y_max+1, x_min:min(x_min+edge_width, x_max)]
            elif char_edge == "right":
                char_slice = char_arr[y_min:y_max+1, max(x_min, x_max-edge_width):x_max+1]
            elif char_edge == "top":
                char_slice = char_arr[y_min:min(y_min+edge_width, y_max), x_min:x_max+1]
            elif char_edge == "bottom":
                char_slice = char_arr[max(y_min, y_max-edge_width):y_max+1, x_min:x_max+1]
            else:
                return 0.0

            if char_slice.size == 0:
                return 0.0

            # Resize to match artifact dimensions
            if edge_type in ["left", "right"]:
                # Match height
                if artifact.shape[0] != char_slice.shape[0]:
                    scale = artifact.shape[0] / char_slice.shape[0]
                    new_w = max(1, int(char_slice.shape[1] * scale))
                    char_slice = cv2.resize(char_slice, (new_w, artifact.shape[0]))
            else:
                # Match width
                if artifact.shape[1] != char_slice.shape[1]:
                    scale = artifact.shape[1] / char_slice.shape[1]
                    new_h = max(1, int(char_slice.shape[0] * scale))
                    char_slice = cv2.resize(char_slice, (artifact.shape[1], new_h))

            # Invert character (so char pixels are high)
            char_inv = 255 - char_slice

            # Template matching
            if edge_type in ["left", "right"]:
                if char_inv.shape[1] <= artifact.shape[1]:
                    result = cv2.matchTemplate(artifact, char_inv, cv2.TM_CCOEFF_NORMED)
                else:
                    result = cv2.matchTemplate(char_inv, artifact, cv2.TM_CCOEFF_NORMED)
            else:
                if char_inv.shape[0] <= artifact.shape[0]:
                    result = cv2.matchTemplate(artifact, char_inv, cv2.TM_CCOEFF_NORMED)
                else:
                    result = cv2.matchTemplate(char_inv, artifact, cv2.TM_CCOEFF_NORMED)

            return float(result.max())

        except Exception:
            return 0.0

    def match_character_improved(self, edge_image: np.ndarray,
                                  edge_type: str,
                                  top_n: int = 10) -> list[tuple[str, float]]:
        """
        Improved character matching using template correlation.

        Args:
            edge_image: The edge region image
            edge_type: 'left' or 'right' (which edge of redaction)

        Returns:
            List of (character, confidence) tuples
        """
        if not self._reference_patterns:
            self.generate_reference_patterns()

        # For LEFT edge of redaction, we're looking at the RIGHT side of characters
        # For RIGHT edge of redaction, we're looking at the LEFT side of characters
        char_edge = "right" if edge_type == "left" else "left"

        # Extract transition zone from edge image
        col_means = edge_image.mean(axis=0)

        # Find intermediate columns (not pure black/white)
        intermediate = np.where((col_means > 20) & (col_means < 235))[0]
        if len(intermediate) == 0:
            return []

        # Extract just the artifact region
        artifact = edge_image[:, intermediate[0]:intermediate[-1]+1]
        if artifact.size == 0:
            return []

        # Normalize
        artifact_norm = cv2.normalize(artifact, None, 0, 255, cv2.NORM_MINMAX)

        scores = []
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

        for char in chars:
            patterns = self._reference_patterns.get(char, {})
            ref_pattern = patterns.get(char_edge)

            if ref_pattern is None or ref_pattern.size == 0:
                continue

            # Resize reference to match artifact height
            if artifact_norm.shape[0] != ref_pattern.shape[0]:
                scale = artifact_norm.shape[0] / ref_pattern.shape[0]
                new_w = max(1, int(ref_pattern.shape[1] * scale))
                ref_resized = cv2.resize(
                    (ref_pattern * 255).astype(np.uint8),
                    (new_w, artifact_norm.shape[0])
                )
            else:
                ref_resized = (ref_pattern * 255).astype(np.uint8)

            # Template matching
            try:
                if ref_resized.shape[1] <= artifact_norm.shape[1]:
                    result = cv2.matchTemplate(
                        artifact_norm, ref_resized, cv2.TM_CCOEFF_NORMED
                    )
                    score = float(result.max())
                else:
                    result = cv2.matchTemplate(
                        ref_resized, artifact_norm, cv2.TM_CCOEFF_NORMED
                    )
                    score = float(result.max())

                if score > 0:
                    scores.append((char, score))
            except:
                continue

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]


def main():
    import sys

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "EFTA00037366.pdf"
    save_debug = "--debug" in sys.argv or "-d" in sys.argv

    print(f"Edge Artifact Analysis: {pdf_path}")
    print("=" * 80)

    analyzer = EdgeArtifactAnalyzer()

    print("\nAnalyzing all redactions...")
    if save_debug:
        print("Debug images will be saved to: debug_edges/")

    results = analyzer.analyze_all_redactions(pdf_path, save_debug=save_debug)

    print(f"\nFound {len(results)} redactions")
    print("-" * 80)

    for i, r in enumerate(results, 1):
        has_artifact_marker = "*" if r["has_artifacts"] else " "
        print(f"\n{has_artifact_marker} Redaction #{i}: ({r['rect'][0]:.0f}, {r['rect'][1]:.0f}) "
              f"Size: {r['width']:.0f}x{r['height']:.0f}")

        if r["context_before"] or r["context_after"]:
            before = r["context_before"][-25:] if r["context_before"] else ""
            after = r["context_after"][:25] if r["context_after"] else ""
            char_range = f"{r['estimated_chars_min']}-{r['estimated_chars_max']}"
            print(f"  Context: \"{before}\" [{char_range} chars] \"{after}\"")

        if r["has_artifacts"]:
            print(f"  Artifact strength: {r['artifact_strength']:.3f}")

            # Show edge-by-edge results
            edges = r.get("edges", {})
            for edge_name, edge_info in edges.items():
                if edge_info.get("has_artifacts"):
                    strength = edge_info.get("strength", 0)
                    print(f"  {edge_name.upper()} edge: strength={strength:.2f}")

            if r["first_char_candidates"]:
                chars = ", ".join(f"'{c}'({s:.2f})" for c, s in r["first_char_candidates"][:3])
                print(f"  First char (left): {chars}")

            if r["last_char_candidates"]:
                chars = ", ".join(f"'{c}'({s:.2f})" for c, s in r["last_char_candidates"][:3])
                print(f"  Last char (right): {chars}")

            if r.get("ascender_candidates"):
                chars = ", ".join(f"'{c}'({s:.2f})" for c, s in r["ascender_candidates"][:3])
                print(f"  Ascenders (top): {chars}")

            if r.get("descender_candidates"):
                chars = ", ".join(f"'{c}'({s:.2f})" for c, s in r["descender_candidates"][:3])
                print(f"  Descenders (bottom): {chars}")

    print("\n" + "=" * 80)
    print("Analysis complete.")
    print("\n* = has detectable edge artifacts")

    if save_debug:
        pdf_name = Path(pdf_path).stem
        print(f"\nDebug images saved to: debug_edges/{pdf_name}/")
        print("  Each redaction folder contains:")
        print("    Edge images:")
        print("      - {left,right,top,bottom}_raw.png       - Original edge capture")
        print("      - {left,right,top,bottom}_enhanced.png  - Histogram equalized")
        print("      - {left,right,top,bottom}_normalized.png - Normalized contrast")
        print("      - {left,right,top,bottom}_inverted.png  - Inverted (artifacts bright)")
        print("    Redaction views:")
        print("      - redaction_context.png         - Original with context")
        print("      - redaction_inverted.png        - Redaction area inverted")
        print("      - redaction_artifacts_highlighted.png - Artifacts in red")
        print("    Character overlays:")
        print("      - candidate_overlay.png         - Best guess characters overlaid")
        print("      - candidate_var_*.png           - Alternative candidates")
        print("    Metadata:")
        print("      - info.txt                      - Redaction metadata")


if __name__ == "__main__":
    main()
