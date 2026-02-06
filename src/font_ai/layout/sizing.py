def estimate_font_size(glyphs):
    if not glyphs:
        return 0.0
    heights = [glyph.shape[0] for glyph in glyphs]
    return float(sum(heights)) / len(heights)
