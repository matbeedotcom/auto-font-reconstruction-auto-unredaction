#!/usr/bin/env python3
"""Detect redactions (black rectangles) in PDF documents."""

import fitz  # pymupdf
import sys
from pathlib import Path


def detect_redactions(pdf_path: str) -> list[dict]:
    """
    Detect redactions in a PDF by finding:
    1. Redaction annotations
    2. Black filled rectangles in the page content
    """
    doc = fitz.open(pdf_path)
    redactions = []

    for page_num, page in enumerate(doc):
        page_redactions = {
            "page": page_num + 1,
            "annotations": [],
            "black_rectangles": [],
            "drawings": []
        }

        # Method 1: Check for redaction annotations
        for annot in page.annots() or []:
            if annot.type[0] == 12:  # Redaction annotation type
                page_redactions["annotations"].append({
                    "rect": list(annot.rect),
                    "type": "redaction_annotation"
                })

        # Method 2: Get all drawings on the page and find black-filled rectangles
        drawings = page.get_drawings()
        for drawing in drawings:
            # Check if it's a filled rectangle with black or near-black fill
            if drawing.get("fill"):
                fill_color = drawing["fill"]
                # Check if fill is black (0,0,0) or very dark
                is_black = False
                if isinstance(fill_color, (list, tuple)):
                    if len(fill_color) == 3:
                        is_black = all(c < 0.1 for c in fill_color)
                    elif len(fill_color) == 1:
                        is_black = fill_color[0] < 0.1
                elif isinstance(fill_color, (int, float)):
                    is_black = fill_color < 0.1

                if is_black:
                    rect = drawing.get("rect")
                    if rect:
                        page_redactions["drawings"].append({
                            "rect": list(rect),
                            "fill": fill_color,
                            "type": "filled_rectangle"
                        })

        if (page_redactions["annotations"] or
            page_redactions["drawings"]):
            redactions.append(page_redactions)

    doc.close()
    return redactions


def analyze_with_image(pdf_path: str, page_num: int = 0, save_debug: bool = False) -> list[dict]:
    """
    Detect black rectangles by rendering to image and using OpenCV.
    This catches redactions that might not be in the vector data.
    """
    import cv2
    import numpy as np

    doc = fitz.open(pdf_path)
    page = doc[page_num]

    # Render page to image at high resolution
    mat = fitz.Matrix(2, 2)  # 2x zoom for better detection
    pix = page.get_pixmap(matrix=mat)

    # Convert to numpy array
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )

    # Convert to BGR for OpenCV
    if pix.n == 4:  # RGBA
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    elif pix.n == 3:  # RGB
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img

    # Convert to grayscale
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # Threshold to find very dark regions (potential redactions)
    _, thresh = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY_INV)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    black_rectangles = []
    debug_img = img_bgr.copy() if save_debug else None

    for contour in contours:
        # Get bounding rectangle
        x, y, w, h = cv2.boundingRect(contour)

        # Filter: redactions are typically rectangular with certain aspect ratios
        area = w * h
        if area < 100:  # Too small
            continue

        # Check if the contour is roughly rectangular
        rect_area = w * h
        contour_area = cv2.contourArea(contour)
        if contour_area < 0.7 * rect_area:  # Not rectangular enough
            continue

        # Convert back to PDF coordinates (accounting for zoom)
        pdf_x = x / 2
        pdf_y = y / 2
        pdf_w = w / 2
        pdf_h = h / 2

        black_rectangles.append({
            "rect": [pdf_x, pdf_y, pdf_x + pdf_w, pdf_y + pdf_h],
            "pixel_rect": [x, y, x + w, y + h],
            "width": pdf_w,
            "height": pdf_h,
            "type": "detected_black_region"
        })

        if save_debug:
            cv2.rectangle(debug_img, (x, y), (x + w, y + h), (0, 0, 255), 2)
            cv2.putText(debug_img, str(len(black_rectangles)),
                       (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    if save_debug:
        cv2.imwrite("redactions_detected.png", debug_img)
        print(f"  Debug image saved to: redactions_detected.png")

    doc.close()
    return black_rectangles


def extract_text_around_redactions(pdf_path: str, redactions: list[dict], page_num: int = 0):
    """Extract text near redactions to understand context."""
    doc = fitz.open(pdf_path)
    page = doc[page_num]

    # Get all text with position info
    text_dict = page.get_text("dict")

    results = []
    for i, redaction in enumerate(redactions, 1):
        rx0, ry0, rx1, ry1 = redaction["rect"]

        # Expand search area slightly
        margin = 5
        search_rect = fitz.Rect(rx0 - margin, ry0 - margin, rx1 + margin, ry1 + margin)

        # Find text blocks that are on the same line (similar y position)
        nearby_text = []
        for block in text_dict.get("blocks", []):
            if block.get("type") == 0:  # Text block
                for line in block.get("lines", []):
                    line_rect = fitz.Rect(line["bbox"])
                    # Check if line is on same vertical level as redaction
                    if abs(line_rect.y0 - ry0) < 15:  # Same line
                        for span in line.get("spans", []):
                            span_rect = fitz.Rect(span["bbox"])
                            # Get text before and after redaction
                            if span_rect.x1 < rx0 - 2:  # Before
                                nearby_text.append(("before", span["text"], span_rect.x1))
                            elif span_rect.x0 > rx1 + 2:  # After
                                nearby_text.append(("after", span["text"], span_rect.x0))

        # Sort by position
        before = [t[1] for t in sorted([x for x in nearby_text if x[0] == "before"], key=lambda x: x[2])]
        after = [t[1] for t in sorted([x for x in nearby_text if x[0] == "after"], key=lambda x: x[2])]

        results.append({
            "redaction_num": i,
            "rect": redaction["rect"],
            "text_before": " ".join(before[-3:]) if before else "",  # Last 3 words before
            "text_after": " ".join(after[:3]) if after else "",  # First 3 words after
        })

    doc.close()
    return results


def main():
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "EFTA00037366.pdf"

    print(f"Analyzing: {pdf_path}")
    print("=" * 70)

    # Method 1: Vector-based detection
    print("\n[1] Vector-based detection (annotations & drawings):")
    redactions = detect_redactions(pdf_path)

    if redactions:
        for page_data in redactions:
            print(f"\nPage {page_data['page']}:")
            if page_data["annotations"]:
                print(f"  Redaction annotations: {len(page_data['annotations'])}")
                for r in page_data["annotations"]:
                    print(f"    - {r['rect']}")
            if page_data["drawings"]:
                print(f"  Black filled shapes: {len(page_data['drawings'])}")
                for r in page_data["drawings"]:
                    print(f"    - rect: {[round(x, 1) for x in r['rect']]}")
    else:
        print("  No vector-based redactions found (redactions are rasterized)")

    # Method 2: Image-based detection
    print("\n[2] Image-based detection (OpenCV):")
    try:
        image_redactions = analyze_with_image(pdf_path, 0, save_debug=True)
        print(f"  Found {len(image_redactions)} black rectangular regions:")

        # Sort by y position (top to bottom), then x (left to right)
        image_redactions.sort(key=lambda r: (r['rect'][1], r['rect'][0]))

        for i, r in enumerate(image_redactions, 1):
            rect = r['rect']
            print(f"    {i:2d}. Position: ({rect[0]:5.0f}, {rect[1]:5.0f}) "
                  f"Size: {r['width']:4.0f} x {r['height']:2.0f}")

    except ImportError as e:
        print(f"  OpenCV not available - skipping image-based detection: {e}")
        image_redactions = []
    except Exception as e:
        print(f"  Error: {e}")
        image_redactions = []

    # Method 3: Context analysis
    if image_redactions:
        print("\n[3] Context analysis (text around redactions):")
        try:
            contexts = extract_text_around_redactions(pdf_path, image_redactions)
            for ctx in contexts:
                before = ctx['text_before'][:30] if ctx['text_before'] else ""
                after = ctx['text_after'][:30] if ctx['text_after'] else ""
                if before or after:
                    print(f"    {ctx['redaction_num']:2d}. \"{before}\" [REDACTED] \"{after}\"")
        except Exception as e:
            print(f"  Error extracting context: {e}")

    print("\n" + "=" * 70)
    print("Analysis complete.")


if __name__ == "__main__":
    main()
