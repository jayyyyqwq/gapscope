"""Draw clean synthetic glyphs."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFont

IMAGE_SIZE = 28
ALPHABET = "ABCDEFGHJKLMNPRSTUVW"  # 20 letters that are hard to confuse by shape alone
FONT_SIZES = (18, 20, 22)
MAX_SHIFT = 2


def render_glyph(char: str, font_size: int = 20, shift: tuple[int, int] = (0, 0)) -> np.ndarray:
    """A bright glyph on a dark background as a float32 array in [0, 1]."""
    if len(char) != 1:
        raise ValueError(f"expected one character, got {char!r}")
    font = ImageFont.load_default(size=font_size)
    img = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), 0)
    draw = ImageDraw.Draw(img)
    left, top, right, bottom = draw.textbbox((0, 0), char, font=font)
    x = (IMAGE_SIZE - (right - left)) // 2 - left + shift[0]
    y = (IMAGE_SIZE - (bottom - top)) // 2 - top + shift[1]
    draw.text((x, y), char, fill=255, font=font)
    return np.asarray(img, dtype=np.float32) / 255.0


HELD_OUT_EVERY = 4  # one variant in four is reserved for testing


def variant_is_held_out(size_index: int, dx: int, dy: int) -> bool:
    """Whether a (size, shift) combination belongs to the test-only quarter."""
    span = 2 * MAX_SHIFT + 1
    number = size_index * span * span + (dx + MAX_SHIFT) * span + (dy + MAX_SHIFT)
    return number % HELD_OUT_EVERY == 0


def random_glyph(char: str, rng: np.random.Generator, held_out: bool = False) -> np.ndarray:
    """A glyph with the small size and position changes a clean generator would make.

    Variants are split into a training pool and a disjoint test pool, so a clean test
    image is never a byte-for-byte copy of a training image.
    """
    while True:
        size_index = int(rng.integers(len(FONT_SIZES)))
        dx, dy = (int(v) for v in rng.integers(-MAX_SHIFT, MAX_SHIFT + 1, size=2))
        if variant_is_held_out(size_index, dx, dy) == held_out:
            return render_glyph(char, FONT_SIZES[size_index], (dx, dy))
