#!/usr/bin/env python3
"""Preprocess WAV audio files for SSL training (wav2vec 2.0 / HuBERT).

Usage:
    python preprocess.py \\
        --input-dir  /data/raw \\
        --output-dir /data/processed \\
        --min-duration 1.0 \\
        --max-duration 30.0 \\
        --chunk-long-audio \\
        --vad-aggressiveness 2 \\
        --normalize \\
        --recursive \\
        --workers 8

    # Or stream directly from Cloudflare R2:
    python preprocess.py \\
        --r2-endpoint https://<account-id>.r2.cloudflarestorage.com \\
        --r2-bucket   my-audio-bucket \\
        --r2-prefix   kaz/raw/ \\
        --output-dir  /data/processed \\
        --chunk-long-audio \\
        --vad-aggressiveness 2

Output:
    <output-dir>/
        *.wav           — resampled 16 kHz mono PCM-16 audio clips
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

    # ------------------------------------------------------------------ I/O
    parser.add_argument(
        "--input-dir",
        type=Path,
        metavar="DIR",
        help="Directory containing raw WAV files (local). "
             "Omit when using --r2-bucket.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        metavar="DIR",
        help="Directory where processed WAV files and manifests are written.",
    )

    # --------------------------------------------------------- Audio settings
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

    # --------------------------------------------------------- Duration filter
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
        help="Maximum clip duration in seconds.",
    )
    parser.add_argument(
        "--chunk-long-audio",
        action="store_true",
        help="Split audio longer than --max-duration into chunks instead of skipping.",
    )

    # ------------------------------------------------------------------- VAD
    parser.add_argument(
        "--vad-aggressiveness",
        type=int,
        choices=[0, 1, 2, 3],
        default=None,
        metavar="0-3",
        help=(
            "Enable Voice Activity Detection to filter non-speech audio "
            "(background music, noise). 0 = least aggressive, 3 = most aggressive. "
            "Recommended value: 2. Requires the webrtcvad package."
        ),
    )

    # ---------------------------------------------------------------- Manifest
    parser.add_argument(
        "--valid-percent",
        type=float,
        default=0.01,
        metavar="FRAC",
        help="Fraction of data reserved for the validation manifest (0 < value < 1).",
    )

    # --------------------------------------------------------------- Execution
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

    # --------------------------------------------------------- Cloudflare R2
    r2 = parser.add_argument_group(
        "Cloudflare R2",
        "Download WAV files directly from a Cloudflare R2 bucket before processing. "
        "Credentials can also be set via the R2_ACCESS_KEY_ID and "
        "R2_SECRET_ACCESS_KEY environment variables.",
    )
    r2.add_argument(
        "--r2-endpoint",
        metavar="URL",
        help="R2 endpoint URL: https://<account-id>.r2.cloudflarestorage.com",
    )
    r2.add_argument(
        "--r2-bucket",
        metavar="NAME",
        help="R2 bucket name.",
    )
    r2.add_argument(
        "--r2-prefix",
        metavar="PATH",
        default="",
        help="Object key prefix (folder path) within the bucket.",
    )
    r2.add_argument(
        "--r2-access-key-id",
        metavar="KEY",
        help="R2 access key ID (or set R2_ACCESS_KEY_ID env var).",
    )
    r2.add_argument(
        "--r2-secret-access-key",
        metavar="SECRET",
        help="R2 secret access key (or set R2_SECRET_ACCESS_KEY env var).",
    )

    args = parser.parse_args(argv)

    # ------------------------------------------------------------ Validation
    if not args.r2_bucket and not args.input_dir:
        parser.error("Either --input-dir or --r2-bucket must be provided.")

    if args.input_dir and not args.input_dir.exists():
        parser.error(f"--input-dir does not exist: {args.input_dir}")

    if args.r2_bucket and not args.r2_endpoint:
        parser.error("--r2-endpoint is required when --r2-bucket is set.")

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
