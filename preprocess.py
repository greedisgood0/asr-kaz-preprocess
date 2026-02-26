#!/usr/bin/env python3
"""Preprocess WAV audio files for SSL training (wav2vec 2.0 / HuBERT).

Usage:
    python preprocess.py \\
        --input-dir  /data/raw \\
        --output-dir /data/processed \\
        --min-duration 1.0 \\
        --max-duration 30.0 \\
        --valid-percent 0.01 \\
        --normalize \\
        --recursive \\
        --workers 8

Output:
    <output-dir>/
        *.wav           — resampled 16 kHz mono PCM-16 audio files
        train.tsv       — fairseq training manifest
        valid.tsv       — fairseq validation manifest
"""

import argparse
import sys
from pathlib import Path

from audio_preprocessing.pipeline import run_pipeline


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="preprocess.py",
        description="Preprocess WAV audio for SSL (wav2vec 2.0 / HuBERT).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # I/O
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory containing raw WAV files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory where processed WAV files and manifests are written.",
    )

    # Audio settings
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        metavar="HZ",
        help="Target sample rate.",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="Apply peak normalization to each clip.",
    )

    # Duration filter
    parser.add_argument(
        "--min-duration",
        type=float,
        default=1.0,
        metavar="SEC",
        help="Minimum clip duration in seconds (clips shorter than this are skipped).",
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=30.0,
        metavar="SEC",
        help="Maximum clip duration in seconds (clips longer than this are skipped).",
    )

    # Manifest
    parser.add_argument(
        "--valid-percent",
        type=float,
        default=0.01,
        metavar="FRAC",
        help="Fraction of data reserved for the validation manifest (0 < value < 1).",
    )

    # Execution
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Scan input directory recursively for WAV files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        metavar="N",
        help="Number of parallel worker threads.",
    )

    args = parser.parse_args(argv)

    # Validate
    if not args.input_dir.exists():
        parser.error(f"--input-dir does not exist: {args.input_dir}")
    if args.min_duration <= 0:
        parser.error("--min-duration must be > 0")
    if args.max_duration <= args.min_duration:
        parser.error("--max-duration must be greater than --min-duration")
    if not (0.0 < args.valid_percent < 1.0):
        parser.error("--valid-percent must be in (0, 1)")

    return args


def main() -> None:
    args = parse_args()
    run_pipeline(args)


if __name__ == "__main__":
    main()
