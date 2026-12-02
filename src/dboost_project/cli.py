"""Command-line entry point for table detection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import cast

from dboost_project.detect import AnalyzerName, DetectionConfig, ModelName, detect_file

MODEL_NAMES: tuple[ModelName, ...] = ("histogram", "gaussian")
ANALYZER_NAMES: tuple[AnalyzerName, ...] = ("discrete", "statistical")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dboost-project",
        description="Detect unusual rows in a headerless CSV table.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    detect = commands.add_parser("detect", help="fit a model and report outliers")
    detect.add_argument("file", type=Path, help="headerless CSV input")
    detect.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default="histogram",
        help="model to fit (default: histogram)",
    )
    detect.add_argument(
        "--analyzer",
        choices=ANALYZER_NAMES,
        default=None,
        help=(
            "analyzer to pair with the model "
            "(default: discrete for histogram, statistical for gaussian)"
        ),
    )
    detect.add_argument("--delimiter", default=",", help="CSV field delimiter")
    detect.add_argument("--format", choices=("text", "json"), default="text")
    detect.add_argument("--peak-threshold", type=float, default=0.8)
    detect.add_argument("--outlier-threshold", type=float, default=0.05)
    detect.add_argument("--max-buckets", type=int, default=8)
    detect.add_argument("--fundep-size", type=int, default=2)
    detect.add_argument("--correlation-threshold", type=float, default=0.7)
    detect.add_argument("--gaussian-tolerance", type=float, default=1.5)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command != "detect":
        parser.error("a command is required")

    config = DetectionConfig(
        model=cast(ModelName, args.model),
        peak_threshold=args.peak_threshold,
        outlier_threshold=args.outlier_threshold,
        max_buckets=args.max_buckets,
        fundep_size=args.fundep_size,
        corr_threshold=args.correlation_threshold,
        gaussian_tolerance=args.gaussian_tolerance,
        analyzer=cast("AnalyzerName | None", args.analyzer),
    )
    try:
        report = detect_file(args.file, config, delimiter=args.delimiter)
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    output = report.to_json() if args.format == "json" else report.to_text()
    sys.stdout.write(output + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
