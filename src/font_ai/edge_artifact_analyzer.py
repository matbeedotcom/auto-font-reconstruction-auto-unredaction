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
        # Cache for fitz-rendered character images: (fontname, fontsize, zoom, char) -> np.ndarray
        self._fitz_char_cache: dict[tuple, np.ndarray] = {}
        # Cache for fitz deviation profiles: (fontname, fontsize, zoom, char, edge_type) -> np.ndarray
        self._fitz_profile_cache: dict[tuple, Optional[np.ndarray]] = {}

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

            # Filter colliding character ink from edge images before analysis.
            # This removes neighboring visible character bleed so that
            # detect_edge_artifact and match_edge_to_characters only see
            # genuine hidden-text artifacts.
            collisions = self._get_colliding_characters(
                pdf_path, page_num, redaction.rect, margin_pt=10
            )
            collision_masks = {}
            if collisions:
                collision_masks = self._filter_edge_collisions(
                    edges_data, redaction.rect, collisions, zoom
                )

                # Save filtered edge images for debugging
                if save_debug:
                    redaction_dir = debug_path / f"redaction_{redaction_idx:02d}"
                    for edge_name, edge_img in edges_data.items():
                        if edge_img is not None and edge_img.size > 0:
                            cv2.imwrite(
                                str(redaction_dir / f"{edge_name}_filtered.png"),
                                edge_img
                            )

            # Detect font info for this redaction to render matching reference chars
            redaction_font_info = self._get_line_font_info(
                pdf_path, page_num, redaction.rect)

            # Analyze each edge
            for edge_type in ["left", "right", "top", "bottom"]:
                edge_img = edges_data.get(edge_type)
                if edge_img is None or edge_img.size == 0:
                    continue

                edge_collision_mask = collision_masks.get(edge_type)

                # Check for artifacts in this edge
                has_artifact, strength = self.detect_edge_artifact(
                    edge_img, edge_type, collision_mask=edge_collision_mask)
                result["edges"][edge_type]["has_artifacts"] = has_artifact
                result["edges"][edge_type]["strength"] = strength

                if has_artifact:
                    result["has_artifacts"] = True

                    # Match characters for this edge, using fitz-rendered profiles
                    # that match the actual PDF font and rendering engine
                    matches, raw_cov, adj_cov = self.match_edge_to_characters(
                        edge_img, edge_type, collision_mask=edge_collision_mask,
                        font_info=redaction_font_info, zoom=zoom)
                    result["edges"][edge_type]["candidates"] = matches
                    result["edges"][edge_type]["raw_coverage"] = raw_cov
                    result["edges"][edge_type]["coverage"] = adj_cov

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

        # Build collision mask after finding the black box, so we can exclude
        # redaction pixels from being counted as "character ink"
        collision_mask = np.zeros(gray.shape[:2], dtype=bool)
        collisions = self._get_colliding_characters(
            pdf_path, page_num, redaction_rect, margin_pt=margin + 1
        )

        if contours:
            largest = max(contours, key=cv2.contourArea)
            box_x, box_y, box_w, box_h = cv2.boundingRect(largest)

            # Build collision mask now that we know the black box bounds.
            # Only count pixels as collision ink if they have actual character
            # ink AND are outside the black redaction box.
            img_origin_x = x0 - margin
            img_origin_y = y0 - margin

            # Create a mask of the black box interior to exclude
            black_box_mask = np.zeros(gray.shape[:2], dtype=bool)
            black_box_mask[box_y:box_y+box_h, box_x:box_x+box_w] = True

            for col in collisions:
                cb = col["bbox"]
                px0 = max(0, int((cb[0] - img_origin_x) * zoom))
                py0 = max(0, int((cb[1] - img_origin_y) * zoom))
                px1 = min(gray.shape[1], int((cb[2] - img_origin_x) * zoom))
                py1 = min(gray.shape[0], int((cb[3] - img_origin_y) * zoom))

                if px1 <= px0 or py1 <= py0:
                    continue

                # Only mask pixels that have ink AND are outside the black box
                char_region = gray[py0:py1, px0:px1]
                box_region = black_box_mask[py0:py1, px0:px1]
                collision_mask[py0:py1, px0:px1] |= (
                    (char_region < 245) & ~box_region
                )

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
                            if not collision_mask[img_y, img_x]:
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
                            if 0 <= img_x < gray.shape[1] and not collision_mask[img_y, img_x]:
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
                            if not collision_mask[img_y, img_x]:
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
                            if 0 <= img_y < gray.shape[0] and not collision_mask[img_y, img_x]:
                                artifact_only[img_y, img_x] = gray[img_y, img_x]

        cv2.imwrite(str(output_dir / "artifacts_only.png"), artifact_only)

        # Save collision mask visualization for debugging
        if np.any(collision_mask):
            collision_vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            collision_vis[collision_mask] = [0, 0, 255]  # Red for collision zones
            cv2.imwrite(str(output_dir / "collision_mask.png"), collision_vis)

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

    def _get_line_font_info(self, pdf_path: str, page_num: int,
                            redaction_rect: tuple) -> dict:
        """
        Extract font metrics from the text span closest to the redaction.

        Returns dict with: size, font, bbox, baseline_y (computed from ascender).
        """
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        x0, y0, x1, y1 = redaction_rect
        text_dict = page.get_text("dict")

        best_span = None
        best_dist = float("inf")

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    sb = span.get("bbox", (0, 0, 0, 0))

                    # Must overlap vertically with the redaction
                    overlap = min(sb[3], y1) - max(sb[1], y0)
                    if overlap < (y1 - y0) * 0.3:
                        continue

                    # Horizontal distance: prefer spans immediately adjacent
                    if sb[2] <= x0:
                        dist = x0 - sb[2]
                    elif sb[0] >= x1:
                        dist = sb[0] - x1
                    else:
                        continue

                    if dist < best_dist:
                        best_dist = dist
                        best_span = span

        doc.close()

        if best_span:
            size = best_span.get("size", 12.0)
            sb = best_span.get("bbox", (0, 0, 0, 0))
            ascender = best_span.get("ascender", 0.8)
            # Baseline = span top + ascender * font_size
            baseline_y = sb[1] + ascender * size
            return {
                "size": size,
                "font": best_span.get("font"),
                "bbox": sb,
                "baseline_y": baseline_y,
            }

        return {"size": 12.0, "font": None, "bbox": None, "baseline_y": y1 - 2}

    def _get_colliding_characters(self, pdf_path: str, page_num: int,
                                   redaction_rect: tuple,
                                   margin_pt: float = 2.0) -> list[dict]:
        """
        Find visible characters whose bounding boxes overlap or nearly touch
        the redaction rect. These characters' anti-aliasing can bleed into the
        redaction edge zone and create false artifacts.

        Args:
            pdf_path: Path to PDF
            page_num: Page number
            redaction_rect: (x0, y0, x1, y1) in PDF coordinates
            margin_pt: Extra margin in PDF points to catch near-touches

        Returns:
            List of dicts with: char, bbox, edge (which redaction edge it collides with)
        """
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        x0, y0, x1, y1 = redaction_rect
        text_dict = page.get_text("rawdict")

        collisions = []

        for block in text_dict.get("blocks", []):
            if block.get("type") != 0:
                continue

            for line in block.get("lines", []):
                for span in line.get("spans", []):
                    chars = span.get("chars", [])
                    for ch in chars:
                        cb = ch.get("bbox", (0, 0, 0, 0))
                        c = ch.get("c", "")

                        # Skip chars fully inside the redaction (they're hidden)
                        if cb[0] >= x0 and cb[2] <= x1 and cb[1] >= y0 and cb[3] <= y1:
                            continue

                        # Check if char bbox overlaps the expanded redaction rect
                        if (cb[2] < x0 - margin_pt or cb[0] > x1 + margin_pt or
                                cb[3] < y0 - margin_pt or cb[1] > y1 + margin_pt):
                            continue

                        # Determine which edge(s) this character collides with.
                        # Require significant overlap in the perpendicular axis
                        # so a char on the line above doesn't count as "left".
                        edges = []
                        v_overlap = min(cb[3], y1) - max(cb[1], y0)
                        h_overlap = min(cb[2], x1) - max(cb[0], x0)
                        redaction_h = y1 - y0
                        redaction_w = x1 - x0

                        # Top/bottom: char above/below, needs horizontal overlap
                        if cb[1] < y0 and cb[3] > y0 - margin_pt and h_overlap > 0:
                            edges.append("top")
                        if cb[3] > y1 and cb[1] < y1 + margin_pt and h_overlap > 0:
                            edges.append("bottom")
                        # Left/right: char beside, needs significant vertical overlap
                        # (at least 30% of redaction height)
                        if (cb[0] < x0 and cb[2] > x0 - margin_pt
                                and v_overlap > redaction_h * 0.3):
                            edges.append("left")
                        if (cb[2] > x1 and cb[0] < x1 + margin_pt
                                and v_overlap > redaction_h * 0.3):
                            edges.append("right")

                        if edges:
                            collisions.append({
                                "char": c,
                                "bbox": cb,
                                "edges": edges,
                            })

        doc.close()
        return collisions

    def _filter_edge_collisions(self, edges_data: dict, redaction_rect: tuple,
                                 collisions: list, zoom: float) -> dict:
        """
        Remove colliding character ink from edge images before analysis.

        For each edge, finds collision character bboxes that affect that edge,
        converts to pixel coords within the edge image, and sets ink pixels
        (< 245 and > 15) to white (255). This removes neighboring character
        bleed while preserving the redaction's black box and background.

        Modifies edges_data in-place. Returns a dict of boolean collision
        masks per edge (True = pixel was collision-filtered) so that
        downstream analysis can exclude these regions from statistics.
        """
        collision_masks = {}
        if not collisions:
            return collision_masks

        x0, y0, x1, y1 = redaction_rect
        edge_margin = 8  # Must match extract_all_edges

        # Same clip rects as extract_all_edges
        edge_clips = {
            "left":   (x0 - edge_margin, y0 - 2, x0 + 4, y1 + 2),
            "right":  (x1 - 4, y0 - 2, x1 + edge_margin, y1 + 2),
            "top":    (x0 - 2, y0 - edge_margin, x1 + 2, y0 + 4),
            "bottom": (x0 - 2, y1 - 4, x1 + 2, y1 + edge_margin),
        }

        for edge_type, edge_img in edges_data.items():
            if edge_img is None or edge_img.size == 0:
                continue

            mask = np.zeros(edge_img.shape[:2], dtype=bool)
            clip = edge_clips[edge_type]
            clip_x0, clip_y0 = clip[0], clip[1]

            for col in collisions:
                if edge_type not in col["edges"]:
                    continue

                cb = col["bbox"]
                px0 = max(0, int((cb[0] - clip_x0) * zoom))
                py0 = max(0, int((cb[1] - clip_y0) * zoom))
                px1 = min(edge_img.shape[1], int((cb[2] - clip_x0) * zoom))
                py1 = min(edge_img.shape[0], int((cb[3] - clip_y0) * zoom))

                if px1 <= px0 or py1 <= py0:
                    continue

                # Only whiteout pixels with actual ink (< 245) that
                # aren't the pure-black redaction box interior (> 15).
                # This preserves the box and background while removing
                # neighboring character bleed.
                region = edge_img[py0:py1, px0:px1]
                ink_not_box = (region < 245) & (region > 15)
                mask[py0:py1, px0:px1] |= ink_not_box
                edge_img[py0:py1, px0:px1] = np.where(
                    ink_not_box, 255, region
                )

            if np.any(mask):
                collision_masks[edge_type] = mask

        return collision_masks

    def _measure_char_edge_widths(self, edge_type: str = "bottom") -> dict[str, int]:
        """
        Measure the bottom/top edge width of each character at the reference font size.
        Returns dict mapping char -> width in pixels at self.font_size.
        """
        chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:'-@_!?"
        widths = {}

        for char in chars:
            img = Image.new('L', (120, 140), color=255)
            draw = ImageDraw.Draw(img)
            draw.text((20, 20), char, font=self.font, fill=0)
            arr = np.array(img)

            non_white = np.where(arr < 250)
            if len(non_white[0]) == 0:
                continue

            y_min, y_max = non_white[0].min(), non_white[0].max()
            x_min, x_max = non_white[1].min(), non_white[1].max()

            if edge_type == "bottom":
                edge_row = arr[y_max, x_min:x_max+1]
            elif edge_type == "top":
                edge_row = arr[y_min, x_min:x_max+1]
            else:
                continue

            dark_px = np.where(edge_row < 200)[0]
            if len(dark_px) > 0:
                widths[char] = dark_px[-1] - dark_px[0] + 1

        return widths

    def match_cluster_to_char(self, cluster_width_px: float, zoom: float,
                               font_size: float, edge_type: str = "bottom",
                               top_n: int = 5) -> list[tuple[str, float]]:
        """
        Match a single artifact cluster to candidate characters based on width.

        The cluster width (in pixels) is compared to the expected bottom/top
        edge width of each character, scaled to the rendering parameters.
        """
        ref_widths = self._measure_char_edge_widths(edge_type)
        if not ref_widths:
            return []

        # Scale factor: cluster is rendered at (font_size * zoom) effective size,
        # reference chars are rendered at self.font_size
        scale = (font_size * zoom) / self.font_size

        scores = []
        for char, ref_w in ref_widths.items():
            expected_px = ref_w * scale
            if expected_px < 1:
                continue

            # Score: how close is the cluster width to the expected width?
            # Use ratio-based scoring (1.0 = perfect match)
            ratio = min(cluster_width_px, expected_px) / max(cluster_width_px, expected_px)
            scores.append((char, ratio))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n]

    def _find_artifact_clusters(self, artifacts_gray: np.ndarray,
                                 box_bounds: tuple) -> dict:
        """
        Find clusters of artifact pixels and classify them by edge.

        Returns dict with 'left', 'right', 'top', 'bottom' lists of clusters.
        Each cluster is {'x_center': float, 'y_center': float, 'width': int, ...}
        """
        box_x, box_y, box_w, box_h = box_bounds
        edge_width = 12

        ys, xs = np.where(artifacts_gray < 245)
        if len(xs) == 0:
            return {"left": [], "right": [], "top": [], "bottom": []}

        # Classify each artifact pixel by which edge it's on
        edge_pixels = {"left": [], "right": [], "top": [], "bottom": []}
        for px, py in zip(xs, ys):
            if py >= box_y and py <= box_y + box_h:
                if px < box_x + edge_width:
                    edge_pixels["left"].append((px, py))
                elif px > box_x + box_w - edge_width:
                    edge_pixels["right"].append((px, py))
            if px >= box_x and px <= box_x + box_w:
                if py < box_y + edge_width:
                    edge_pixels["top"].append((px, py))
                elif py > box_y + box_h - edge_width:
                    edge_pixels["bottom"].append((px, py))

        result = {}
        for edge_name, pixels in edge_pixels.items():
            if not pixels:
                result[edge_name] = []
                continue

            # Cluster by the axis parallel to the edge
            # Bottom/top: cluster by x (horizontal position)
            # Left/right: cluster by y (vertical position)
            if edge_name in ("bottom", "top"):
                positions = sorted(set(p[0] for p in pixels))
            else:
                positions = sorted(set(p[1] for p in pixels))

            clusters = []
            if positions:
                current = [positions[0]]
                for i in range(1, len(positions)):
                    if positions[i] - positions[i - 1] <= 5:
                        current.append(positions[i])
                    else:
                        clusters.append(current)
                        current = [positions[i]]
                clusters.append(current)

            cluster_infos = []
            for c in clusters:
                center = (min(c) + max(c)) / 2
                width = max(c) - min(c) + 1
                cluster_infos.append({
                    "center": center,
                    "min": min(c),
                    "max": max(c),
                    "width": width,
                })

            result[edge_name] = cluster_infos

        return result

    def _save_character_overlay(self, pdf_path: str, page_num: int,
                                 redaction, result: dict, output_dir: Path,
                                 zoom: float = 24.0):
        """
        Place candidate characters at positions determined by artifact analysis.

        Uses artifact cluster positions from artifacts_only.png to determine WHERE
        characters are, then inserts candidates at those exact PDF coordinates.
        """
        x0, y0, x1, y1 = redaction.rect
        margin = 15

        # Get font info from the nearest text span on the same line
        font_info = self._get_line_font_info(pdf_path, page_num, redaction.rect)
        font_size = font_info["size"]
        text_baseline_y = font_info["baseline_y"]

        # Get candidate characters per edge
        first_chars = result.get("first_char_candidates", [])
        last_chars = result.get("last_char_candidates", [])
        descender_chars = result.get("descender_candidates", [])
        ascender_chars = result.get("ascender_candidates", [])

        # Load artifacts_only to find character positions
        artifacts_path = output_dir / "artifacts_only.png"
        artifacts_gray = None
        artifact_clusters = {"left": [], "right": [], "top": [], "bottom": []}

        if artifacts_path.exists():
            artifacts_gray = cv2.imread(str(artifacts_path), cv2.IMREAD_GRAYSCALE)
            if artifacts_gray is not None:
                # Find the black box bounds in the context image
                ctx_path = output_dir / "redaction_context.png"
                if ctx_path.exists():
                    ctx_gray = cv2.imread(str(ctx_path), cv2.IMREAD_GRAYSCALE)
                    if ctx_gray is not None:
                        _, black_mask = cv2.threshold(ctx_gray, 15, 255, cv2.THRESH_BINARY_INV)
                        contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        if contours:
                            largest = max(contours, key=cv2.contourArea)
                            box_bounds = cv2.boundingRect(largest)
                            artifact_clusters = self._find_artifact_clusters(
                                artifacts_gray, box_bounds
                            )

        # Open a fresh copy of the PDF to draw on
        doc = fitz.open(pdf_path)
        page = doc[page_num]

        # Cover the redaction with a white rectangle
        pad = 1
        white_rect = fitz.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad)
        page.draw_rect(white_rect, color=(1, 1, 1), fill=(1, 1, 1))

        # Image coordinate origin: PDF (x0 - margin, y0 - margin) = pixel (0, 0)
        img_origin_x = x0 - margin
        img_origin_y = y0 - margin

        # Insert characters at artifact-detected positions
        chars_placed = 0

        # Left edge → first character (position is always x0)
        has_left = result["edges"]["left"]["has_artifacts"]
        if has_left and first_chars:
            char = first_chars[0][0]
            page.insert_text(
                fitz.Point(x0, text_baseline_y),
                char, fontname="tiro", fontsize=font_size, color=(0.7, 0, 0),
            )
            chars_placed += 1

        # Right edge → last character (position is always x1 - char_width)
        has_right = result["edges"]["right"]["has_artifacts"]
        if has_right and last_chars:
            char = last_chars[0][0]
            # Position at right edge minus approximate char width
            char_width = font_size * 0.5  # rough estimate
            page.insert_text(
                fitz.Point(x1 - char_width, text_baseline_y),
                char, fontname="tiro", fontsize=font_size, color=(0.7, 0, 0),
            )
            chars_placed += 1

        # Bottom edge artifacts → per-cluster character matching by width
        for cluster in artifact_clusters.get("bottom", []):
            pdf_x = cluster["center"] / zoom + img_origin_x
            if not (x0 <= pdf_x <= x1):
                continue

            # Match this specific cluster to a character based on its width
            matches = self.match_cluster_to_char(
                cluster["width"], zoom, font_size, edge_type="bottom"
            )
            if matches:
                char, score = matches[0]
                char_w_offset = font_size * 0.3
                page.insert_text(
                    fitz.Point(pdf_x - char_w_offset, text_baseline_y),
                    char, fontname="tiro", fontsize=font_size,
                    color=(0, 0, 0.7),  # Blue for bottom-edge matches
                )
                chars_placed += 1

        # Top edge artifacts → per-cluster character matching by width
        for cluster in artifact_clusters.get("top", []):
            pdf_x = cluster["center"] / zoom + img_origin_x
            if not (x0 <= pdf_x <= x1):
                continue

            matches = self.match_cluster_to_char(
                cluster["width"], zoom, font_size, edge_type="top"
            )
            if matches:
                char, score = matches[0]
                char_w_offset = font_size * 0.3
                page.insert_text(
                    fitz.Point(pdf_x - char_w_offset, text_baseline_y),
                    char, fontname="tiro", fontsize=font_size,
                    color=(0, 0.5, 0),  # Green for top-edge matches
                )
                chars_placed += 1

        # Render the modified page
        clip = fitz.Rect(x0 - margin, y0 - margin, x1 + margin, y1 + margin)
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat, clip=clip)

        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
            pix.height, pix.width, pix.n
        )
        if pix.n >= 3:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Overlay artifact pixels as bright markers
        if artifacts_gray is not None:
            if artifacts_gray.shape[:2] != img_bgr.shape[:2]:
                artifacts_gray = cv2.resize(artifacts_gray, (img_bgr.shape[1], img_bgr.shape[0]))
            artifact_mask = artifacts_gray < 245
            img_bgr[artifact_mask] = [255, 100, 0]  # Blue markers

        # Annotation
        conf_parts = [f"{chars_placed} chars placed"]
        if first_chars:
            conf_parts.append(f"First: {first_chars[0][0]}({first_chars[0][1]:.0%})")
        if last_chars:
            conf_parts.append(f"Last: {last_chars[0][0]}({last_chars[0][1]:.0%})")
        bottom_count = len(artifact_clusters.get("bottom", []))
        top_count = len(artifact_clusters.get("top", []))
        if bottom_count:
            conf_parts.append(f"Bottom: {bottom_count} positions")
        if top_count:
            conf_parts.append(f"Top: {top_count} positions")
        conf_text = " | ".join(conf_parts)
        cv2.putText(img_bgr, conf_text, (5, img_bgr.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 200), 1)

        cv2.imwrite(str(output_dir / "candidate_overlay.png"), img_bgr)

        doc.close()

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

    def _find_box_boundary(self, edge_image: np.ndarray,
                            edge_type: str,
                            half_width: int = 8) -> tuple:
        """
        Find the box edge boundary and box extent in an edge image.

        Uses column/row medians to identify where the black box is, then
        returns the boundary position, band width, and box row/col range.

        Returns (boundary_index, half_width, box_start, box_end) or
        (None, 0, 0, 0) if not found.
        """
        if edge_type in ["left", "right"]:
            col_medians = np.median(edge_image, axis=0)
            box_cols = np.where(col_medians < 15)[0]
            if len(box_cols) == 0:
                return None, 0, 0, 0

            if edge_type == "left":
                boundary = box_cols[0]
            else:
                boundary = box_cols[-1]

            # Find box row extent: rows that have black pixels in box columns
            if edge_type == "right":
                box_region = edge_image[:, :boundary+1]
            else:
                box_region = edge_image[:, boundary:]
            row_has_box = np.any(box_region < 15, axis=1)
            box_rows = np.where(row_has_box)[0]
            if len(box_rows) == 0:
                return None, 0, 0, 0
            return boundary, half_width, box_rows[0], box_rows[-1] + 1
        else:
            row_medians = np.median(edge_image, axis=1)
            box_rows = np.where(row_medians < 15)[0]
            if len(box_rows) == 0:
                return None, 0, 0, 0

            if edge_type == "top":
                boundary = box_rows[0]
            else:
                boundary = box_rows[-1]

            # Find box column extent
            if edge_type == "bottom":
                box_region = edge_image[:boundary+1, :]
            else:
                box_region = edge_image[boundary:, :]
            col_has_box = np.any(box_region < 15, axis=0)
            box_cols = np.where(col_has_box)[0]
            if len(box_cols) == 0:
                return None, 0, 0, 0
            return boundary, half_width, box_cols[0], box_cols[-1] + 1

    def detect_edge_artifact(self, edge_image: np.ndarray,
                              edge_type: str,
                              collision_mask: np.ndarray = None) -> tuple[bool, float]:
        """
        Detect if an edge image contains character artifacts.

        Returns (has_artifact, strength).
        collision_mask: optional boolean mask (True = collision-filtered pixel,
                        exclude from statistics).
        """
        if edge_image is None or edge_image.size == 0:
            return False, 0.0

        # Find the box boundary and extent, then analyze a fixed band
        # around the boundary. Also crop to just the box rows/cols to avoid
        # bimodal deviation from margin areas.
        boundary, half_width, box_start, box_end = self._find_box_boundary(edge_image, edge_type)
        if boundary is None:
            return False, 0.0

        if edge_type in ["left", "right"]:
            t_start = max(0, boundary - half_width)
            t_end = min(edge_image.shape[1], boundary + half_width + 1)
            zone = edge_image[box_start:box_end, t_start:t_end]
            zone_mask = collision_mask[box_start:box_end, t_start:t_end] if collision_mask is not None else None
        else:
            t_start = max(0, boundary - half_width)
            t_end = min(edge_image.shape[0], boundary + half_width + 1)
            zone = edge_image[t_start:t_end, box_start:box_end]
            zone_mask = collision_mask[t_start:t_end, box_start:box_end] if collision_mask is not None else None

        if zone.size == 0:
            return False, 0.0

        # Check for non-uniform patterns (artifacts)
        # Uniform anti-aliasing has low variance across the perpendicular axis
        # Exclude rows/cols that have collision-filtered pixels
        if edge_type in ["left", "right"]:
            if zone_mask is not None:
                # Skip rows where any pixel was collision-filtered
                clean_rows = ~zone_mask.any(axis=1)
                clean_zone = zone[clean_rows]
            else:
                clean_zone = zone
            if clean_zone.shape[0] == 0:
                return False, 0.0
            row_stds = clean_zone.std(axis=1)
            high_var_count = np.sum(row_stds > 15)
            strength = high_var_count / clean_zone.shape[0]
        else:
            if zone_mask is not None:
                clean_cols = ~zone_mask.any(axis=0)
                clean_zone = zone[:, clean_cols]
            else:
                clean_zone = zone
            if clean_zone.shape[1] == 0:
                return False, 0.0
            col_stds = clean_zone.std(axis=0)
            high_var_count = np.sum(col_stds > 15)
            strength = high_var_count / clean_zone.shape[1]

        has_artifact = strength > 0.1  # At least 10% of rows/cols have artifacts

        return has_artifact, strength

    def match_edge_to_characters(self, edge_image: np.ndarray,
                                  edge_type: str,
                                  top_n: int = 10,
                                  collision_mask: np.ndarray = None,
                                  font_info: dict = None,
                                  zoom: float = 16.0) -> list[tuple[str, float]]:
        """
        Match an edge image against character patterns using deviation analysis.

        The key insight: character artifacts show up as DEVIATIONS from the
        uniform anti-aliasing gradient of the box edge. We extract this deviation
        pattern and match it against the expected deviation pattern each character
        would produce.

        Args:
            edge_image: The edge region image
            edge_type: 'left', 'right', 'top', or 'bottom'
            collision_mask: optional boolean mask (True = collision-filtered pixel,
                            exclude from mean/deviation computation).
            font_info: dict with 'size' and 'font' from _get_line_font_info.
                       When provided, reference characters are rendered with fitz
                       using the detected font to match the PDF's rendering engine.
            zoom: Zoom level used for rendering (must match analysis zoom).

        Returns:
            List of (character, confidence) tuples
        """
        if edge_image is None or edge_image.size == 0:
            return []

        # Step 1: Find box boundary and extent, then crop to box rows/cols.
        # This avoids bimodal deviation from margin areas where the box
        # doesn't exist (white margin + black box = misleading mean).
        boundary, half_width, box_start, box_end = self._find_box_boundary(edge_image, edge_type)
        if boundary is None:
            return []

        if edge_type in ["left", "right"]:
            # Crop to box row extent and transition zone columns
            t_start = max(0, boundary - half_width)
            t_end = min(edge_image.shape[1], boundary + half_width + 1)
            cropped = edge_image[box_start:box_end, t_start:t_end]
            cropped_mask = (collision_mask[box_start:box_end, t_start:t_end]
                           if collision_mask is not None else None)

            # Compute column means excluding collision pixels
            col_means = np.zeros(cropped.shape[1], dtype=np.float32)
            for x in range(cropped.shape[1]):
                col = cropped[:, x].astype(np.float32)
                if cropped_mask is not None:
                    valid = ~cropped_mask[:, x]
                    if valid.any():
                        col_means[x] = col[valid].mean()
                    else:
                        col_means[x] = col.mean()
                else:
                    col_means[x] = col.mean()

            # Deviation from column mean, zeroing out collision pixels
            artifact_deviation = np.zeros_like(cropped, dtype=np.float32)
            for x in range(cropped.shape[1]):
                artifact_deviation[:, x] = cropped[:, x].astype(np.float32) - col_means[x]
            if cropped_mask is not None:
                artifact_deviation[cropped_mask] = 0.0
        else:
            # Crop to box column extent and transition zone rows
            t_start = max(0, boundary - half_width)
            t_end = min(edge_image.shape[0], boundary + half_width + 1)
            cropped = edge_image[t_start:t_end, box_start:box_end]
            cropped_mask = (collision_mask[t_start:t_end, box_start:box_end]
                           if collision_mask is not None else None)

            # Compute row means excluding collision pixels
            row_means = np.zeros(cropped.shape[0], dtype=np.float32)
            for y in range(cropped.shape[0]):
                row = cropped[y, :].astype(np.float32)
                if cropped_mask is not None:
                    valid = ~cropped_mask[y, :]
                    if valid.any():
                        row_means[y] = row[valid].mean()
                    else:
                        row_means[y] = row.mean()
                else:
                    row_means[y] = row.mean()

            # Deviation from row mean, zeroing out collision pixels
            artifact_deviation = np.zeros_like(cropped, dtype=np.float32)
            for y in range(cropped.shape[0]):
                artifact_deviation[y, :] = cropped[y, :].astype(np.float32) - row_means[y]
            if cropped_mask is not None:
                artifact_deviation[cropped_mask] = 0.0

        if artifact_deviation.size == 0:
            return []

        # Step 3: Convert deviation to a 1D profile for matching
        # This profile represents the "shape" of the character edge
        # Exclude collision-affected rows/cols from the profile
        if edge_type in ["left", "right"]:
            # Profile along the height (vertical profile of character edge)
            # Use absolute deviation - we care about the magnitude of deviation
            deviation_profile = np.abs(artifact_deviation).max(axis=1)
            # Zero out rows that had collision pixels (entire row is unreliable)
            if cropped_mask is not None:
                collision_rows = cropped_mask.any(axis=1)
                deviation_profile[collision_rows] = 0.0
        else:
            # Profile along the width (horizontal profile for ascenders/descenders)
            deviation_profile = np.abs(artifact_deviation).max(axis=0)
            if cropped_mask is not None:
                collision_cols = cropped_mask.any(axis=0)
                deviation_profile[collision_cols] = 0.0

        # Reject if max deviation is too small — below this threshold the
        # "signal" is just sub-pixel anti-aliasing noise, not a real character
        # artifact.  Real artifacts produce deviations of 20-250 gray levels;
        # noise is typically < 10.
        max_abs_deviation = deviation_profile.max()
        if max_abs_deviation < 12:
            return [], 0.0, 0.0

        # Normalize profile
        if max_abs_deviation > 0:
            deviation_profile = deviation_profile / max_abs_deviation

        # Step 3b: Compute artifact coverage — what fraction of the profile
        # has significant deviation. Use sqrt to soften the penalty:
        # moderate coverage (0.25) → sqrt → 0.50 (reasonable)
        # sparse coverage (0.06) → sqrt → 0.24 (heavy penalty)
        # full coverage (1.0) → sqrt → 1.0 (no penalty)
        significant = deviation_profile > 0.15
        raw_coverage = significant.sum() / len(deviation_profile) if len(deviation_profile) > 0 else 0.0
        coverage = np.sqrt(raw_coverage)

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

        # Determine whether to use fitz-rendered profiles (preferred) or PIL fallback.
        # fitz rendering matches the actual PDF rendering engine for accurate profiles.
        use_fitz = False
        fitz_fontname = "tiro"
        fitz_fontsize = 12.0
        if font_info:
            fitz_fontsize = font_info.get("size", 12.0)
            # Map PDF font names to fitz built-in names
            pdf_font = font_info.get("font", "")
            if pdf_font and "times" in pdf_font.lower():
                fitz_fontname = "tiro"  # Times-Roman
            elif pdf_font and "arial" in pdf_font.lower():
                fitz_fontname = "helv"  # Helvetica (closest to Arial)
            elif pdf_font and "helvetica" in pdf_font.lower():
                fitz_fontname = "helv"
            elif pdf_font and "courier" in pdf_font.lower():
                fitz_fontname = "cour"
            else:
                fitz_fontname = "tiro"  # Default to Times-Roman for serif docs
            use_fitz = True

        scores = []
        for char in chars:
            # Generate deviation profile for this character's edge
            if use_fitz:
                char_profile = self._get_char_deviation_profile_fitz(
                    char, edge_type, fitz_fontname, fitz_fontsize, zoom)
            else:
                char_profile = self._get_char_deviation_profile(char, edge_type)
            if char_profile is None or len(char_profile) == 0:
                continue

            # Compare profiles using correlation, scaled by coverage
            score = self._compare_deviation_profiles(deviation_profile, char_profile)
            score *= coverage
            if score > 0:
                scores.append((char, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_n], float(raw_coverage), float(coverage)

    def _render_char_fitz(self, char: str, fontname: str = "tiro",
                          fontsize: float = 12.0, zoom: float = 16.0) -> Optional[np.ndarray]:
        """
        Render a single character using fitz/MuPDF, matching how the PDF renders text.

        Creates a tiny in-memory PDF, inserts the character, and renders it
        at the specified zoom. This ensures reference profiles match the actual
        rendering engine's glyph shapes.

        Returns grayscale numpy array of the rendered character, or None on failure.
        """
        cache_key = (fontname, fontsize, zoom, char)
        if cache_key in self._fitz_char_cache:
            return self._fitz_char_cache[cache_key]

        try:
            # Create a small page with generous margins
            doc = fitz.open()
            page = doc.new_page(width=100, height=100)

            # Insert character at a known baseline position
            baseline_y = 60.0
            x_pos = 30.0
            page.insert_text(
                fitz.Point(x_pos, baseline_y),
                char,
                fontname=fontname,
                fontsize=fontsize,
            )

            # Render at the same zoom used for analysis
            mat = fitz.Matrix(zoom, zoom)
            pix = page.get_pixmap(matrix=mat, alpha=False)
            img_bytes = pix.tobytes("png")
            doc.close()

            # Convert to grayscale numpy array
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            if img is None:
                return None

            self._fitz_char_cache[cache_key] = img
            return img

        except Exception:
            return None

    def _get_char_deviation_profile_fitz(self, char: str, edge_type: str,
                                          fontname: str = "tiro",
                                          fontsize: float = 12.0,
                                          zoom: float = 16.0) -> Optional[np.ndarray]:
        """
        Generate deviation profile using fitz-rendered character (matches PDF rendering).

        Same logic as _get_char_deviation_profile but renders with MuPDF instead of PIL,
        ensuring glyph shapes match what appears in the actual PDF.
        """
        cache_key = (fontname, fontsize, zoom, char, edge_type)
        if cache_key in self._fitz_profile_cache:
            return self._fitz_profile_cache[cache_key]

        try:
            char_arr = self._render_char_fitz(char, fontname, fontsize, zoom)
            if char_arr is None:
                return None

            # Find character bounds (non-white pixels)
            non_white = np.where(char_arr < 250)
            if len(non_white[0]) == 0:
                self._fitz_profile_cache[cache_key] = None
                return None

            y_min, y_max = non_white[0].min(), non_white[0].max()
            x_min, x_max = non_white[1].min(), non_white[1].max()

            # Extract edge profile — same logic as _get_char_deviation_profile
            if edge_type == "left":
                profile = []
                for y in range(y_min, y_max + 1):
                    row = char_arr[y, x_min:x_max+1]
                    dark_pixels = np.where(row < 200)[0]
                    if len(dark_pixels) > 0:
                        profile.append(dark_pixels[0])
                    else:
                        profile.append(x_max - x_min)
                profile = np.array(profile, dtype=np.float32)
                if profile.max() > 0:
                    profile = 1.0 - (profile / profile.max())

            elif edge_type == "right":
                profile = []
                for y in range(y_min, y_max + 1):
                    row = char_arr[y, x_min:x_max+1]
                    dark_pixels = np.where(row < 200)[0]
                    if len(dark_pixels) > 0:
                        profile.append(len(row) - dark_pixels[-1] - 1)
                    else:
                        profile.append(x_max - x_min)
                profile = np.array(profile, dtype=np.float32)
                if profile.max() > 0:
                    profile = 1.0 - (profile / profile.max())

            elif edge_type == "top":
                profile = []
                for x in range(x_min, x_max + 1):
                    col = char_arr[y_min:y_max+1, x]
                    dark_pixels = np.where(col < 200)[0]
                    if len(dark_pixels) > 0:
                        profile.append(dark_pixels[0])
                    else:
                        profile.append(y_max - y_min)
                profile = np.array(profile, dtype=np.float32)
                if profile.max() > 0:
                    profile = 1.0 - (profile / profile.max())

            elif edge_type == "bottom":
                profile = []
                for x in range(x_min, x_max + 1):
                    col = char_arr[y_min:y_max+1, x]
                    dark_pixels = np.where(col < 200)[0]
                    if len(dark_pixels) > 0:
                        profile.append(len(col) - dark_pixels[-1] - 1)
                    else:
                        profile.append(y_max - y_min)
                profile = np.array(profile, dtype=np.float32)
                if profile.max() > 0:
                    profile = 1.0 - (profile / profile.max())
            else:
                return None

            self._fitz_profile_cache[cache_key] = profile
            return profile

        except Exception:
            self._fitz_profile_cache[cache_key] = None
            return None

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
