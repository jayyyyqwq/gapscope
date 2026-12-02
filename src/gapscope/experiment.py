"""The experiment: one model trained clean, one trained with degradation."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from gapscope.dataset import fixed, make_dataset, uniform_up_to

DEFAULT_SEVERITIES = (0.0, 0.25, 0.5, 0.75, 1.0)
MAX_COMPONENTS = 64


def build_model(seed: int, n_samples: int) -> Pipeline:
    components = min(MAX_COMPONENTS, n_samples - 1)
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=components, random_state=seed)),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )


@dataclass(frozen=True)
class GapResult:
    severities: tuple[float, ...]
    clean_trained: tuple[float, ...]  # accuracy per severity
    augmented: tuple[float, ...]

    @property
    def gap(self) -> float:
        """Accuracy lost by the clean-trained model between clean and worst scans."""
        return self.clean_trained[0] - self.clean_trained[-1]

    @property
    def recovered(self) -> float:
        """Accuracy the augmented model wins back on the worst scans."""
        return self.augmented[-1] - self.clean_trained[-1]

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "gap": self.gap, "recovered": self.recovered}


def run_experiment(
    classes: int = 20,
    train_per_class: int = 60,
    test_per_class: int = 25,
    severities: tuple[float, ...] = DEFAULT_SEVERITIES,
    seed: int = 0,
) -> GapResult:
    if classes < 2 or train_per_class < 2 or test_per_class < 1 or not severities:
        raise ValueError(
            "need classes >= 2, train_per_class >= 2, test_per_class >= 1 and severities"
        )
    rng = np.random.default_rng(seed)

    x_clean, y_clean = make_dataset(train_per_class, fixed(0.0), rng, classes)
    x_aug, y_aug = make_dataset(train_per_class, uniform_up_to(1.0), rng, classes)
    clean_model = build_model(seed, len(y_clean)).fit(x_clean, y_clean)
    aug_model = build_model(seed, len(y_aug)).fit(x_aug, y_aug)

    clean_acc: list[float] = []
    aug_acc: list[float] = []
    for severity in severities:
        x_test, y_test = make_dataset(test_per_class, fixed(severity), rng, classes, held_out=True)
        clean_acc.append(float(clean_model.score(x_test, y_test)))
        aug_acc.append(float(aug_model.score(x_test, y_test)))
    return GapResult(tuple(severities), tuple(clean_acc), tuple(aug_acc))
