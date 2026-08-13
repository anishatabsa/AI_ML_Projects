"""Renders a captured terminal transcript to a PNG "screenshot" for the
Assignment II report (this sandboxed environment has no GUI to screenshot
directly, so terminal transcripts are rendered as images instead)."""

from __future__ import annotations

import sys

from PIL import Image, ImageDraw, ImageFont

FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def render(
    title: str, text_path: str, out_path: str, font_size: int = 15, max_width_chars: int = 118
) -> None:
    with open(text_path) as f:
        lines = f.read().splitlines()

    wrapped = []
    for line in lines:
        if len(line) <= max_width_chars:
            wrapped.append(line)
        else:
            while len(line) > max_width_chars:
                wrapped.append(line[:max_width_chars])
                line = "    " + line[max_width_chars:]
            wrapped.append(line)

    font = ImageFont.truetype(FONT_PATH, font_size)
    title_font = ImageFont.truetype(FONT_BOLD_PATH, font_size + 4)

    char_w = font.getlength("M")
    line_h = int(font_size * 1.45)
    pad_x, pad_top, pad_bottom = 28, 70, 28

    width = int(char_w * max_width_chars) + pad_x * 2
    height = pad_top + line_h * len(wrapped) + pad_bottom

    bg = (24, 26, 32)
    fg = (223, 226, 233)
    accent = (88, 200, 130)
    bar = (40, 43, 51)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, width, 46], fill=bar)
    draw.ellipse([18, 16, 30, 28], fill=(237, 106, 94))
    draw.ellipse([38, 16, 50, 28], fill=(245, 191, 79))
    draw.ellipse([58, 16, 70, 28], fill=(97, 194, 88))
    draw.text((86, 14), title, font=title_font, fill=(210, 214, 222))

    y = pad_top
    for line in wrapped:
        color = fg
        if line.strip().startswith("="):
            color = accent
        elif "PASSED" in line or "passed" in line or "MET" in line and "NOT MET" not in line:
            color = (108, 217, 138)
        elif "FAILED" in line or "ERROR" in line:
            color = (235, 108, 108)
        elif "WARNING" in line or "WARN" in line:
            color = (232, 191, 96)
        draw.text((pad_x, y), line, font=font, fill=color)
        y += line_h

    img.save(out_path)
    print(f"Saved {out_path} ({width}x{height})")


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2], sys.argv[3])
