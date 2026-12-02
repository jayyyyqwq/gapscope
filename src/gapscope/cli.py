"""Command line: ``gapscope demo`` and ``gapscope run``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from gapscope.experiment import GapResult, run_experiment
from gapscope.render import ALPHABET

BAR_WIDTH = 30


def bar(value: float) -> str:
    filled = round(value * BAR_WIDTH)
    return "#" * filled + "." * (BAR_WIDTH - filled)


def format_report(result: GapResult) -> str:
    lines = [
        f"{'severity':>8}  {'clean-trained':<{BAR_WIDTH + 8}} {'augmented':<{BAR_WIDTH + 8}}",
    ]
    for s, c, a in zip(result.severities, result.clean_trained, result.augmented, strict=True):
        lines.append(f"{s:>8.2f}  {bar(c)} {c:4.0%}  {bar(a)} {a:4.0%}")
    lines.append("")
    lines.append(
        f"gap of the clean-trained model: {result.gap * 100:.0f} percentage points "
        f"({result.clean_trained[0]:.0%} on clean, "
        f"{result.clean_trained[-1]:.0%} at maximum simulated degradation)"
    )
    lines.append(
        "augmentation change at maximum degradation: "
        f"{result.recovered * 100:+.0f} percentage points"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="gapscope", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="run with the default settings")
    run = sub.add_parser("run", help="run with your own settings")
    run.add_argument("--classes", type=int, default=20, help=f"1 to {len(ALPHABET)}")
    run.add_argument("--train-per-class", type=int, default=60)
    run.add_argument("--test-per-class", type=int, default=25)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--out", type=Path, help="also write the results as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        result = run_experiment()
        out = None
    else:
        result = run_experiment(
            args.classes, args.train_per_class, args.test_per_class, seed=args.seed
        )
        out = args.out
    print(format_report(result))
    if out is not None:
        out.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
