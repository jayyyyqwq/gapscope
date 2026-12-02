"""Test render-trained classifiers on the handwritten digits bundled with scikit-learn."""

from collections import Counter

import numpy as np
from PIL import Image
from sklearn.datasets import load_digits

from gapscope.degrade import degrade
from gapscope.experiment import build_model
from gapscope.render import IMAGE_SIZE, random_glyph


def preprocess(scan: np.ndarray) -> np.ndarray:
    ink = Image.fromarray(np.uint8(scan * (255 / 16)))
    resized = ink.resize((16, 16), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE))
    offset = (IMAGE_SIZE - 16) // 2
    canvas.paste(resized, (offset, offset))
    return np.asarray(canvas, dtype=np.float32).ravel() / 255


def main() -> None:
    glyph_rng = np.random.default_rng(0)
    noise_rng = np.random.default_rng(1)
    clean, augmented = [], []
    labels = np.repeat(np.arange(10), 60)
    for digit in labels:
        glyph = random_glyph(str(digit), glyph_rng)
        clean.append(glyph.ravel())
        augmented.append(degrade(glyph, float(noise_rng.uniform()), noise_rng).ravel())
    digits = load_digits()
    scans = np.stack([preprocess(scan) for scan in digits.images])
    for name, inputs in (("clean", clean), ("augmented", augmented)):
        classifier = build_model(0, len(labels)).fit(np.stack(inputs), labels)
        predicted = classifier.predict(scans)
        errors = np.flatnonzero(predicted != digits.target)
        print(name, "correct", len(scans) - len(errors), "/", len(scans))
        pairs = Counter((int(digits.target[i]), int(predicted[i])) for i in errors)
        for (actual, guess), count in pairs.most_common(3):
            index = next(i for i in errors if digits.target[i] == actual and predicted[i] == guess)
            print(f"  {actual} -> {guess}: {count} cases, example row {index}")


if __name__ == "__main__":
    main()
