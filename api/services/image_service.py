from pathlib import Path

import numpy as np
import cv2
import fitz

from api.services.analysis_service import get_debug_dir, get_result, _analyzer
from api.services import pdf_service


def get_redaction_dir(doc_id: str, redaction_idx: int) -> Path | None:
    """Get the debug directory for a specific redaction."""
    debug_dir = get_debug_dir(doc_id)
    # Analyzer uses 1-based indexing for directory names: redaction_01, redaction_02, ...
    redaction_dir = debug_dir / f"redaction_{redaction_idx + 1:02d}"
    if redaction_dir.exists():
        return redaction_dir
    return None


def get_edge_image_path(doc_id: str, redaction_idx: int,
                        edge_type: str, variant: str = "raw") -> Path | None:
    """Get path to an edge image file."""
    rd = get_redaction_dir(doc_id, redaction_idx)
    if rd is None:
        return None
    filename = f"{edge_type}_{variant}.png"
    path = rd / filename
    return path if path.exists() else None


def get_artifact_image_path(doc_id: str, redaction_idx: int,
                            variant: str = "only") -> Path | None:
    """Get path to an artifact visualization image."""
    rd = get_redaction_dir(doc_id, redaction_idx)
    if rd is None:
        return None
    variant_map = {
        "only": "artifacts_only.png",
        "inverted": "artifacts_only_inverted.png",
        "highlighted": "artifacts_only_highlighted.png",
        "context": "redaction_context.png",
        "context_inverted": "redaction_inverted.png",
        "context_enhanced": "redaction_enhanced.png",
        "context_highlighted": "redaction_artifacts_highlighted.png",
    }
    filename = variant_map.get(variant)
    if filename is None:
        return None
    path = rd / filename
    return path if path.exists() else None


def get_overlay_image_path(doc_id: str, redaction_idx: int) -> Path | None:
    """Get path to the candidate overlay image."""
    rd = get_redaction_dir(doc_id, redaction_idx)
    if rd is None:
        return None
    path = rd / "candidate_overlay.png"
    return path if path.exists() else None


def get_collision_mask_path(doc_id: str, redaction_idx: int) -> Path | None:
    """Get path to the collision mask image."""
    rd = get_redaction_dir(doc_id, redaction_idx)
    if rd is None:
        return None
    path = rd / "collision_mask.png"
    return path if path.exists() else None


def generate_preview_image(doc_id: str, redaction_idx: int,
                           page_num: int = 0,
                           redaction_opacity: float = 0.2) -> bytes | None:
    """
    Generate a composite preview showing:
    - The redaction box at reduced opacity
    - Edge artifacts at full opacity
    - Candidate characters overlaid on top
    """
    rd = get_redaction_dir(doc_id, redaction_idx)
    if rd is None:
        return None

    ctx_path = rd / "redaction_context.png"
    artifacts_path = rd / "artifacts_only.png"
    if not ctx_path.exists():
        return None

    # Layer 1: Load base context and lighten the black redaction fill
    base = cv2.imread(str(ctx_path), cv2.IMREAD_COLOR)
    if base is None:
        return None
    original = base.copy()

    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    dark_mask = gray < 15  # Pure-black redaction fill pixels

    result = base.astype(np.float32)
    result[dark_mask] = result[dark_mask] * redaction_opacity + 255.0 * (1.0 - redaction_opacity)
    result = result.astype(np.uint8)

    # Layer 2: Stamp artifacts at full opacity from the original image
    if artifacts_path.exists():
        artifacts = cv2.imread(str(artifacts_path), cv2.IMREAD_GRAYSCALE)
        if artifacts is not None:
            if artifacts.shape[:2] != result.shape[:2]:
                artifacts = cv2.resize(artifacts, (result.shape[1], result.shape[0]))
            artifact_mask = artifacts < 245
            result[artifact_mask] = original[artifact_mask]

    # Layer 3: Render and composite candidate characters
    analysis = get_result(doc_id, page_num)
    if analysis is not None and redaction_idx < len(analysis.redactions):
        rd_data = analysis.redactions[redaction_idx]
        char_layer = _render_candidate_chars(doc_id, page_num, rd_data, result.shape)
        if char_layer is not None:
            char_gray = cv2.cvtColor(char_layer, cv2.COLOR_BGR2GRAY)
            char_mask = char_gray < 250
            result[char_mask] = char_layer[char_mask]

    success, png_data = cv2.imencode(".png", result)
    if not success:
        return None
    return png_data.tobytes()


def _render_candidate_chars(doc_id: str, page_num: int,
                            redaction, target_shape: tuple) -> np.ndarray | None:
    """
    Render candidate characters onto a white background matching the
    redaction context image dimensions.
    """
    pdf_path = str(pdf_service.get_pdf_path(doc_id))
    rect = redaction.rect
    x0, y0, x1, y1 = rect.x0, rect.y0, rect.x1, rect.y1
    margin = 15

    # Infer zoom from the target image dimensions
    expected_pdf_w = (x1 - x0) + 2 * margin
    zoom = target_shape[1] / expected_pdf_w

    # Get font info from nearby text
    font_info = _analyzer._get_line_font_info(pdf_path, page_num, (x0, y0, x1, y1))
    font_size = font_info["size"]
    baseline_y = font_info["baseline_y"]

    # Get candidate chars from analysis result
    first_chars = [(c.char, c.confidence) for c in redaction.first_char_candidates]
    last_chars = [(c.char, c.confidence) for c in redaction.last_char_candidates]

    # Find artifact clusters for position-based character placement
    rd_dir = get_redaction_dir(doc_id, redaction.index)
    artifact_clusters = {"left": [], "right": [], "top": [], "bottom": []}
    if rd_dir is not None:
        art_path = rd_dir / "artifacts_only.png"
        ctx_path = rd_dir / "redaction_context.png"
        if art_path.exists() and ctx_path.exists():
            art_gray = cv2.imread(str(art_path), cv2.IMREAD_GRAYSCALE)
            ctx_gray = cv2.imread(str(ctx_path), cv2.IMREAD_GRAYSCALE)
            if art_gray is not None and ctx_gray is not None:
                _, black_mask = cv2.threshold(ctx_gray, 15, 255, cv2.THRESH_BINARY_INV)
                contours, _ = cv2.findContours(black_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    box_bounds = cv2.boundingRect(largest)
                    artifact_clusters = _analyzer._find_artifact_clusters(art_gray, box_bounds)

    # Open fresh PDF and render characters on white background
    doc = fitz.open(pdf_path)
    page = doc[page_num]

    # Cover redaction with white
    pad = 1
    page.draw_rect(fitz.Rect(x0 - pad, y0 - pad, x1 + pad, y1 + pad),
                   color=(1, 1, 1), fill=(1, 1, 1))

    img_origin_x = x0 - margin
    img_origin_y = y0 - margin

    # Left edge -> first character
    edges = redaction.edges
    if edges.get("left") and edges["left"].has_artifacts and first_chars:
        page.insert_text(fitz.Point(x0, baseline_y),
                         first_chars[0][0], fontname="tiro",
                         fontsize=font_size, color=(0.7, 0, 0))

    # Right edge -> last character
    if edges.get("right") and edges["right"].has_artifacts and last_chars:
        char_width = font_size * 0.5
        page.insert_text(fitz.Point(x1 - char_width, baseline_y),
                         last_chars[0][0], fontname="tiro",
                         fontsize=font_size, color=(0.7, 0, 0))

    # Bottom edge clusters
    for cluster in artifact_clusters.get("bottom", []):
        pdf_x = cluster["center"] / zoom + img_origin_x
        if not (x0 <= pdf_x <= x1):
            continue
        matches = _analyzer.match_cluster_to_char(
            cluster["width"], zoom, font_size, edge_type="bottom")
        if matches:
            page.insert_text(fitz.Point(pdf_x - font_size * 0.3, baseline_y),
                             matches[0][0], fontname="tiro",
                             fontsize=font_size, color=(0, 0, 0.7))

    # Top edge clusters
    for cluster in artifact_clusters.get("top", []):
        pdf_x = cluster["center"] / zoom + img_origin_x
        if not (x0 <= pdf_x <= x1):
            continue
        matches = _analyzer.match_cluster_to_char(
            cluster["width"], zoom, font_size, edge_type="top")
        if matches:
            page.insert_text(fitz.Point(pdf_x - font_size * 0.3, baseline_y),
                             matches[0][0], fontname="tiro",
                             fontsize=font_size, color=(0, 0.5, 0))

    # Render
    clip = fitz.Rect(x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    mat = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=mat, clip=clip)

    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n >= 3:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    doc.close()

    # Resize to match target if needed
    if img_bgr.shape[:2] != target_shape[:2]:
        img_bgr = cv2.resize(img_bgr, (target_shape[1], target_shape[0]))

    return img_bgr
