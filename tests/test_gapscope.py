import numpy as np
import pytest

from gapscope.cli import bar, format_report, main
from gapscope.dataset import fixed, make_dataset, uniform_up_to
from gapscope.degrade import degrade
from gapscope.experiment import GapResult, run_experiment
from gapscope.render import ALPHABET, IMAGE_SIZE, render_glyph


def test_render_shape_range_and_determinism() -> None:
    a, b = render_glyph("A"), render_glyph("A")
    assert a.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert a.dtype == np.float32
    assert 0.0 <= a.min() and a.max() <= 1.0 and a.max() > 0.5
    assert np.array_equal(a, b)


def test_different_letters_look_different() -> None:
    assert not np.array_equal(render_glyph("A"), render_glyph("W"))


def test_render_rejects_non_single_characters() -> None:
    with pytest.raises(ValueError):
        render_glyph("AB")


def test_degrade_severity_zero_is_identity() -> None:
    img = render_glyph("K")
    assert np.array_equal(degrade(img, 0.0, np.random.default_rng(0)), img)


def test_degrade_rejects_bad_severity() -> None:
    with pytest.raises(ValueError):
        degrade(render_glyph("K"), 1.5, np.random.default_rng(0))


def test_degrade_damage_grows_with_severity_and_stays_in_range() -> None:
    img = render_glyph("R")
    errors = []
    for severity in (0.2, 0.6, 1.0):
        out = degrade(img, severity, np.random.default_rng(1))
        assert out.min() >= 0.0 and out.max() <= 1.0
        errors.append(float(np.mean((out - img) ** 2)))
    assert errors == sorted(errors)


def test_dataset_is_balanced_and_shaped() -> None:
    x, y = make_dataset(7, fixed(0.0), np.random.default_rng(0), classes=5)
    assert x.shape == (35, IMAGE_SIZE * IMAGE_SIZE)
    assert sorted(np.bincount(y).tolist()) == [7] * 5


def test_dataset_validates_arguments() -> None:
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError):
        make_dataset(0, fixed(0.0), rng)
    with pytest.raises(ValueError):
        make_dataset(3, fixed(0.0), rng, classes=len(ALPHABET) + 1)


def test_uniform_sampler_stays_below_maximum() -> None:
    rng = np.random.default_rng(0)
    draws = [uniform_up_to(0.4)(rng) for _ in range(200)]
    assert max(draws) <= 0.4 and min(draws) >= 0.0


def test_experiment_shows_a_gap_and_augmentation_helps() -> None:
    result = run_experiment(classes=10, train_per_class=40, test_per_class=15, seed=0)
    assert result.clean_trained[0] > 0.9, "a clean-trained model should ace clean glyphs"
    assert result.gap > 0.2, f"expected a real gap, got {result.gap:.2f}"
    assert result.recovered > 0.0, f"augmentation should help, got {result.recovered:.2f}"
    assert sum(result.augmented) > sum(result.clean_trained), "augmentation should win overall"


def test_experiment_is_repeatable() -> None:
    a = run_experiment(classes=4, train_per_class=15, test_per_class=8, seed=3)
    b = run_experiment(classes=4, train_per_class=15, test_per_class=8, seed=3)
    assert a == b


def test_gap_result_arithmetic() -> None:
    r = GapResult((0.0, 1.0), (0.99, 0.60), (0.95, 0.90))
    assert r.gap == pytest.approx(0.39)
    assert r.recovered == pytest.approx(0.30)
    assert r.to_dict()["gap"] == pytest.approx(0.39)


def test_bar_and_report_format() -> None:
    assert bar(0.0).count("#") == 0 and bar(1.0).count("#") == 30
    text = format_report(GapResult((0.0, 1.0), (0.99, 0.60), (0.95, 0.90)))
    assert "gap of the clean-trained model: 39 percentage points" in text


def test_cli_run_writes_json(tmp_path) -> None:
    out = tmp_path / "r.json"
    args = ["run", "--classes", "4", "--train-per-class", "10", "--test-per-class", "5"]
    code = main([*args, "--out", str(out)])
    assert code == 0 and out.exists() and '"gap"' in out.read_text(encoding="utf-8")


def test_clean_test_images_never_duplicate_training_images() -> None:
    rng = np.random.default_rng(0)
    x_train, _ = make_dataset(60, fixed(0.0), rng, classes=5)
    x_test, _ = make_dataset(25, fixed(0.0), rng, classes=5, held_out=True)
    train_rows = {row.tobytes() for row in x_train}
    assert not any(row.tobytes() in train_rows for row in x_test)


def test_variant_pools_are_disjoint_and_both_nonempty() -> None:
    from gapscope.render import FONT_SIZES, MAX_SHIFT, variant_is_held_out

    flags = [
        variant_is_held_out(i, dx, dy)
        for i in range(len(FONT_SIZES))
        for dx in range(-MAX_SHIFT, MAX_SHIFT + 1)
        for dy in range(-MAX_SHIFT, MAX_SHIFT + 1)
    ]
    assert 0 < sum(flags) < len(flags)


def test_experiment_rejects_settings_that_cannot_train() -> None:
    for kwargs in (
        {"classes": 1},
        {"train_per_class": 1},
        {"test_per_class": 0},
        {"severities": ()},
    ):
        with pytest.raises(ValueError):
            run_experiment(**kwargs)
