#!/usr/bin/env python3
"""Draw the Roku app's channel icons and splash screen into ../images/ (TD-608).

Run from anywhere: `python3 roku-metrics-app/tools/make_images.py`. Needs Pillow and the DejaVu fonts
(`fonts-dejavu-core`). The images are committed, so this only needs running to change them. The colours are
the Tizen dashboard's (`tizen-metrics-app/css/style.css`): background #0d1117, card #161b22, blue #58a6ff,
green #3fb950, text #e6edf3 and #8b949e.

Sizes are Roku's: the focused channel icon 540×405 (FHD) and 290×218 (HD), the splash 1920×1080.
"""
from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

IMAGES = Path(__file__).resolve().parent.parent / "images"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

BG = (13, 17, 23)
CARD = (22, 27, 34)
BORDER = (48, 54, 61)
BLUE = (88, 166, 255)
GREEN = (63, 185, 80)
TEXT = (230, 237, 243)
DIM = (139, 148, 158)


def loss_curve(n: int, floor: float, wobble: float, phase: float) -> list[float]:
    """A falling training-loss shape in [0, 1], 1 at the start."""
    return [floor + (1 - floor) * math.exp(-4.0 * i / (n - 1)) + wobble * math.sin(i * 1.7 + phase) * (1 - i / n)
            for i in range(n)]


def draw_chart(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], width: int) -> None:
    x0, y0, x1, y1 = box
    for k in range(1, 4):
        y = y0 + (y1 - y0) * k // 4
        d.line([(x0, y), (x1, y)], fill=BORDER, width=max(1, width // 3))
    for series, colour in ((loss_curve(24, 0.32, 0.0, 0.0), GREEN), (loss_curve(24, 0.12, 0.05, 0.4), BLUE)):
        pts = [(x0 + (x1 - x0) * i / (len(series) - 1), y1 - (y1 - y0) * v) for i, v in enumerate(series)]
        d.line(pts, fill=colour, width=width, joint="curve")


def icon(size: tuple[int, int], path: Path) -> None:
    w, h = size
    img = Image.new("RGB", size, BG)
    d = ImageDraw.Draw(img)
    pad = w // 14
    d.rounded_rectangle([pad, pad, w - pad, h - pad], radius=w // 24, fill=CARD, outline=BORDER, width=max(2, w // 180))
    title = ImageFont.truetype(FONT_BOLD, h // 7)
    d.text((pad * 2, pad * 1.6), "ADAI", font=title, fill=TEXT)
    sub = ImageFont.truetype(FONT, h // 16)
    d.text((pad * 2, pad * 1.6 + h // 6), "TRAINING METRICS", font=sub, fill=DIM)
    draw_chart(d, (pad * 2, int(h * 0.48), w - pad * 2, h - pad * 2), max(3, w // 90))
    img.save(path, optimize=True)


def splash(path: Path) -> None:
    w, h = 1920, 1080
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    title = ImageFont.truetype(FONT_BOLD, 120)
    sub = ImageFont.truetype(FONT, 44)
    for text, font, y, colour in (("ADAI", title, 330, TEXT), ("TRAINING METRICS", sub, 480, DIM)):
        tw = d.textlength(text, font=font)
        d.text(((w - tw) / 2, y), text, font=font, fill=colour)
    draw_chart(d, (560, 600, 1360, 820), 6)
    img.save(path, optimize=True)


def main() -> None:
    IMAGES.mkdir(exist_ok=True)
    icon((540, 405), IMAGES / "icon_focus_fhd.png")
    icon((290, 218), IMAGES / "icon_focus_hd.png")
    splash(IMAGES / "splash_fhd.png")


if __name__ == "__main__":
    main()
