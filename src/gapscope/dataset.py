"""Build labelled sets of glyph images."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from gapscope.degrade import degrade
from gapscope.render import ALPHABET, random_glyph

SeveritySampler = Callable[[np.random.Generator], float]


def fixed(severity: float) -> SeveritySampler:
    """Every sample gets the same severity."""
    return lambda _rng: severity


def uniform_up_to(maximum: float) -> SeveritySampler:
    """Each sample gets a severity drawn uniformly from [0, maximum]."""
    return lambda rng: float(rng.uniform(0.0, maximum))


def make_dataset(
    per_class: int,
    severity: SeveritySampler,
    rng: np.random.Generator,
    classes: int = len(ALPHABET),
    held_out: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Flattened images ``X`` of shape (n, pixels) and integer labels ``y``.

    ``held_out=True`` draws from the test-only glyph variants.
    """
    if not 1 <= classes <= len(ALPHABET):
        raise ValueError(f"classes must be between 1 and {len(ALPHABET)}")
    if per_class < 1:
        raise ValueError("per_class must be at least 1")

    images: list[np.ndarray] = []
    labels: list[int] = []
    for label, char in enumerate(ALPHABET[:classes]):
        for _ in range(per_class):
            images.append(degrade(random_glyph(char, rng, held_out), severity(rng), rng).ravel())
            labels.append(label)
    order = rng.permutation(len(labels))
    return np.stack(images)[order], np.asarray(labels)[order]
