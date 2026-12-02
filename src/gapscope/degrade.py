"""Make clean glyphs look like they came off a poor scan."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

MAX_ROTATION_DEG = 20.0
MAX_BLUR_RADIUS = 1.6
MAX_NOISE_SIGMA = 0.35
MAX_CONTRAST_LOSS = 0.6
MAX_BRIGHTNESS_SHIFT = 0.3


def degrade(img: np.ndarray, severity: float, rng: np.random.Generator) -> np.ndarray:
    """Apply rotation, blur, low contrast, a lifted background and noise.

    ``severity`` runs from 0 (returns the image unchanged) to 1 (a bad scan).
    """
    if not 0.0 <= severity <= 1.0:
        raise ValueError(f"severity must be in [0, 1], got {severity}")
    if severity == 0.0:
        return img.copy()

    pil = Image.fromarray((img * 255).astype(np.uint8))
    angle = rng.uniform(-1.0, 1.0) * MAX_ROTATION_DEG * severity
    pil = pil.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=0)
    pil = pil.filter(ImageFilter.GaussianBlur(radius=MAX_BLUR_RADIUS * severity))
    out = np.asarray(pil, dtype=np.float32) / 255.0

    out = out * (1.0 - MAX_CONTRAST_LOSS * severity * rng.uniform(0.5, 1.0))
    out = out + MAX_BRIGHTNESS_SHIFT * severity * rng.uniform(0.0, 1.0)
    out = out + rng.normal(0.0, MAX_NOISE_SIGMA * severity, size=out.shape).astype(np.float32)
    return np.clip(out, 0.0, 1.0)
