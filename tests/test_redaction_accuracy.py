#!/usr/bin/env python3
"""
Evaluate EdgeArtifactAnalyzer on a real redacted PDF against a known names list.

Analyzes all redactions in a PDF, uses edge artifact candidates + estimated
character count to narrow down which names from the list could match each
redaction. Reports filtering power and candidate lists.

Usage:
    .venv/bin/python tests/test_redaction_accuracy.py
    .venv/bin/python tests/test_redaction_accuracy.py --pdf EFTA00037366.pdf --names names.txt
    .venv/bin/python tests/test_redaction_accuracy.py --debug
"""
import argparse
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import fitz

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.font_ai.edge_artifact_analyzer import EdgeArtifactAnalyzer

ASCENDER_CHARS = set("bdfhkltABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
DESCENDER_CHARS = set("gjpqy")


# ---------------------------------------------------------------------------
# Name helpers
# ---------------------------------------------------------------------------

def clean_name(raw: str) -> str:
    """Remove parenthetical nicknames and extra whitespace."""
    cleaned = re.sub(r'"[^"]*"\s*', "", raw)
    cleaned = re.sub(r"\([^)]*\)\s*", "", cleaned)
    return cleaned.strip()


def generate_name_variants(raw_name: str) -> dict[str, str]:
    """Parse a name into full/first/last variants."""
    name = clean_name(raw_name)
    parts = name.split()
    if not parts:
        return {}

    first = parts[0]
    last = parts[-1] if len(parts) > 1 else parts[0]

    return {
        "full": name,
        "first": first,
        "last": last,
    }


def chars_from_candidates(cands: list, n: int = 10) -> set[str]:
    """Extract character set from top-N candidates."""
    out = set()
    for c in cands[:n]:
        ch = c[0] if isinstance(c, (list, tuple)) else c.get("char", "")
        if ch:
            out.add(ch)
    return out


def format_candidates(cands: list, n: int = 5) -> str:
    """Format top candidates as a string."""
    parts = []
    for c in cands[:n]:
        if isinstance(c, (list, tuple)):
            parts.append(f"{c[0]}({c[1]:.0%})")
        else:
            parts.append(f"{c.get('char', '?')}({c.get('confidence', 0):.0%})")
    return " ".join(parts) if parts else "(none)"


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

@dataclass
class RedactionMatch:
    """Results of matching names against a single redaction."""
    index: int
    rect: tuple
    width: float
    height: float
    context_before: str
    context_after: str
    est_chars_min: int
    est_chars_max: int
    has_artifacts: bool
    artifact_strength: float

    # Edge candidates
    first_char_cands: list = field(default_factory=list)
    last_char_cands: list = field(default_factory=list)
    ascender_cands: list = field(default_factory=list)
    descender_cands: list = field(default_factory=list)

    # Font info
    font_size: float = 12.0

    # Filtering results
    total_names: int = 0
    after_length_filter: int = 0
    after_first_filter: int = 0
    after_last_filter: int = 0
    after_asc_filter: int = 0
    after_desc_filter: int = 0
    final_matches: list = field(default_factory=list)
    constraints_used: list = field(default_factory=list)


def measure_text_width(text: str, fontname: str = "tiro", fontsize: float = 12.0) -> float:
    """Measure the rendered width of text in PDF points."""
    return fitz.get_text_length(text, fontname=fontname, fontsize=fontsize)


def match_names_to_redaction(
    result: dict,
    redaction_idx: int,
    all_variants: list[tuple[str, str, str]],
    font_info: dict = None,
) -> RedactionMatch:
    """Match name variants against a single redaction's constraints."""
    rect = result.get("rect", (0, 0, 0, 0))
    width = rect[2] - rect[0]
    height = rect[3] - rect[1]

    # Use detected font size, fallback to 12pt
    font_size = font_info.get("size", 12.0) if font_info else 12.0
    # Use tiro (Times-Roman built-in) for width measurement
    fontname = "tiro"

    # Width tolerance: allow 15% slack for font metric differences
    width_tolerance = 0.15
    min_width = width * (1.0 - width_tolerance)
    max_width = width * (1.0 + width_tolerance)

    first_cands = result.get("first_char_candidates", [])
    last_cands = result.get("last_char_candidates", [])
    asc_cands = result.get("ascender_candidates", [])
    desc_cands = result.get("descender_candidates", [])

    first_set = chars_from_candidates(first_cands)
    last_set = chars_from_candidates(last_cands)
    asc_set = chars_from_candidates(asc_cands)
    desc_set = chars_from_candidates(desc_cands)

    rm = RedactionMatch(
        index=redaction_idx,
        rect=rect,
        width=width,
        height=height,
        context_before=result.get("context_before", ""),
        context_after=result.get("context_after", ""),
        est_chars_min=0,
        est_chars_max=0,
        has_artifacts=result.get("has_artifacts", False),
        artifact_strength=result.get("artifact_strength", 0.0),
        first_char_cands=first_cands,
        last_char_cands=last_cands,
        ascender_cands=asc_cands,
        descender_cands=desc_cands,
        total_names=len(all_variants),
        font_size=font_size,
    )

    # Progressive filtering
    remaining = list(all_variants)

    # 1. Width filter — measure actual rendered width of each name
    remaining = [(vt, txt, raw) for vt, txt, raw in remaining
                 if min_width <= measure_text_width(txt, fontname, font_size) <= max_width]
    rm.after_length_filter = len(remaining)
    rm.constraints_used.append(f"width({min_width:.0f}-{max_width:.0f}pt @ {font_size:.1f}pt)")

    # 2. First char filter
    if first_set:
        remaining = [(vt, txt, raw) for vt, txt, raw in remaining
                     if txt[0] in first_set]
        rm.after_first_filter = len(remaining)
        rm.constraints_used.append(f"first_char({','.join(sorted(first_set))})")
    else:
        rm.after_first_filter = len(remaining)

    # 3. Last char filter
    if last_set:
        remaining = [(vt, txt, raw) for vt, txt, raw in remaining
                     if txt[-1] in last_set]
        rm.after_last_filter = len(remaining)
        rm.constraints_used.append(f"last_char({','.join(sorted(last_set))})")
    else:
        rm.after_last_filter = len(remaining)

    # 4. Ascender filter (text should contain at least one ascender from candidates)
    if asc_set:
        remaining = [(vt, txt, raw) for vt, txt, raw in remaining
                     if set(c for c in txt if c in ASCENDER_CHARS) & asc_set]
        rm.after_asc_filter = len(remaining)
        rm.constraints_used.append(f"ascenders({','.join(sorted(asc_set))})")
    else:
        rm.after_asc_filter = len(remaining)

    # 5. Descender filter (text should contain at least one descender from candidates)
    if desc_set:
        remaining = [(vt, txt, raw) for vt, txt, raw in remaining
                     if set(c for c in txt if c in DESCENDER_CHARS) & desc_set]
        rm.after_desc_filter = len(remaining)
        rm.constraints_used.append(f"descenders({','.join(sorted(desc_set))})")
    else:
        rm.after_desc_filter = len(remaining)

    rm.final_matches = remaining
    return rm


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_name_matching(
    pdf_path: str,
    names_file: str,
    zoom: float = 16.0,
    save_debug: bool = False,
    output_dir: str = "tests/results",
) -> list[RedactionMatch]:
    """Analyze a real PDF and match redactions against names."""
    # Load names and generate variants
    names = [line.strip() for line in open(names_file) if line.strip()]
    all_variants: list[tuple[str, str, str]] = []  # (variant_type, text, raw_name)
    for raw in names:
        for vtype, text in generate_name_variants(raw).items():
            if text.strip():
                all_variants.append((vtype, text, raw))

    print(f"PDF: {pdf_path}")
    print(f"Names: {len(names)} ({len(all_variants)} variants)")
    print()

    # Analyze
    analyzer = EdgeArtifactAnalyzer()
    t0 = time.time()
    debug_dir = output_dir if save_debug else "debug_edges"
    results = analyzer.analyze_all_redactions(
        pdf_path, page_num=0, zoom=zoom,
        save_debug=save_debug, debug_dir=debug_dir,
    )
    elapsed = time.time() - t0
    print(f"Analysis: {len(results)} redactions in {elapsed:.1f}s\n")

    # Get font info for each redaction
    font_infos = []
    for r in results:
        rect = r.get("rect", (0, 0, 0, 0))
        fi = analyzer._get_line_font_info(pdf_path, 0, rect)
        font_infos.append(fi)

    # Match names to each redaction
    matches = []
    for i, r in enumerate(results):
        rm = match_names_to_redaction(r, i, all_variants, font_info=font_infos[i])
        matches.append(rm)

    # Print results
    print_results(matches, len(names), len(all_variants))

    # Save detailed JSON
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(matches, out_dir / "name_matching_results.json")

    return matches


def print_results(matches: list[RedactionMatch], num_names: int, num_variants: int):
    """Print formatted results."""
    print("=" * 70)
    print("  Name Matching Results")
    print("=" * 70)

    total_with_constraints = 0
    total_narrowed = 0
    best_reductions = []

    for rm in matches:
        has_constraints = bool(
            chars_from_candidates(rm.first_char_cands) or
            chars_from_candidates(rm.last_char_cands) or
            chars_from_candidates(rm.ascender_cands) or
            chars_from_candidates(rm.descender_cands)
        )

        print(f"\n--- Redaction {rm.index} ---")
        print(f"  Size: {rm.width:.0f} x {rm.height:.0f} pt  |  "
              f"Font: {rm.font_size:.1f}pt  |  "
              f"Strength: {rm.artifact_strength:.0%}")
        if rm.context_before:
            ctx = rm.context_before[-35:]
            print(f"  Before: ...{ctx}")
        if rm.context_after:
            ctx = rm.context_after[:35]
            print(f"  After: {ctx}...")

        # Show edge candidates
        edges = [
            ("First char (L)", rm.first_char_cands),
            ("Last char  (R)", rm.last_char_cands),
            ("Ascenders  (T)", rm.ascender_cands),
            ("Descenders (B)", rm.descender_cands),
        ]
        for label, cands in edges:
            if cands:
                print(f"  {label}: {format_candidates(cands)}")

        if not has_constraints:
            print(f"  >> No character candidates. Width filter: "
                  f"{rm.total_names} -> {rm.after_length_filter}")
            continue

        total_with_constraints += 1

        # Show progressive filtering
        print(f"  Filtering: {rm.total_names} variants")
        print(f"    Width:      -> {rm.after_length_filter}")
        if chars_from_candidates(rm.first_char_cands):
            print(f"    First char: -> {rm.after_first_filter}")
        if chars_from_candidates(rm.last_char_cands):
            print(f"    Last char:  -> {rm.after_last_filter}")
        if chars_from_candidates(rm.ascender_cands):
            print(f"    Ascenders:  -> {rm.after_asc_filter}")
        if chars_from_candidates(rm.descender_cands):
            print(f"    Descenders: -> {rm.after_desc_filter}")

        n_final = len(rm.final_matches)
        reduction = 1.0 - (n_final / rm.total_names) if rm.total_names > 0 else 0.0
        print(f"  >> Final: {n_final} matches ({reduction:.0%} eliminated)")

        if n_final > 0 and n_final <= 20:
            for vt, txt, raw in rm.final_matches:
                tw = measure_text_width(txt, "tiro", rm.font_size)
                print(f"     [{vt:5s}] {txt:<25s} ({tw:.1f}pt / {rm.width:.1f}pt)")
        elif n_final > 20:
            for vt, txt, raw in rm.final_matches[:10]:
                tw = measure_text_width(txt, "tiro", rm.font_size)
                print(f"     [{vt:5s}] {txt:<25s} ({tw:.1f}pt / {rm.width:.1f}pt)")
            print(f"     ... and {n_final - 10} more")

        if n_final < rm.after_length_filter:
            total_narrowed += 1
            best_reductions.append((rm.index, rm.after_length_filter, n_final, reduction))

    # Summary
    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print(f"{'=' * 70}")
    print(f"  Total redactions:          {len(matches)}")
    print(f"  With character candidates: {total_with_constraints}")
    print(f"  Further narrowed by chars: {total_narrowed}")

    if best_reductions:
        print(f"\n  Best narrowing results:")
        best_reductions.sort(key=lambda x: x[3], reverse=True)
        for idx, before, after, pct in best_reductions:
            print(f"    R{idx}: {before} -> {after} ({pct:.0%} eliminated)")

    print(f"{'=' * 70}")


def save_json(matches: list[RedactionMatch], path: Path):
    """Save results as JSON."""
    data = []
    for rm in matches:
        data.append({
            "index": rm.index,
            "rect": list(rm.rect),
            "width": rm.width,
            "height": rm.height,
            "context_before": rm.context_before,
            "context_after": rm.context_after,
            "font_size": rm.font_size,
            "has_artifacts": rm.has_artifacts,
            "artifact_strength": rm.artifact_strength,
            "constraints": rm.constraints_used,
            "filtering": {
                "total": rm.total_names,
                "after_length": rm.after_length_filter,
                "after_first_char": rm.after_first_filter,
                "after_last_char": rm.after_last_filter,
                "after_ascenders": rm.after_asc_filter,
                "after_descenders": rm.after_desc_filter,
                "final": len(rm.final_matches),
            },
            "matches": [
                {"variant": vt, "text": txt, "raw_name": raw}
                for vt, txt, raw in rm.final_matches[:50]
            ],
        })
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nDetailed results saved to {path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Match names against redactions in a real PDF")
    parser.add_argument("--pdf", default="EFTA00037366.pdf",
                        help="Path to redacted PDF")
    parser.add_argument("--names", default="names.txt",
                        help="Path to names file (one per line)")
    parser.add_argument("--zoom", type=float, default=16.0)
    parser.add_argument("--debug", action="store_true",
                        help="Save debug images")
    parser.add_argument("--output-dir", default="tests/results")
    args = parser.parse_args()

    run_name_matching(
        pdf_path=args.pdf,
        names_file=args.names,
        zoom=args.zoom,
        save_debug=args.debug,
        output_dir=args.output_dir,
    )
