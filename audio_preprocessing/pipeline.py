"""Pipeline orchestration: discover WAV files, process in parallel, write manifests."""

import argparse
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

from tqdm import tqdm

from .manifest import ManifestWriter
from .processor import AudioProcessor, ProcessingConfig


def discover_wav_files(input_dir: Path, recursive: bool) -> List[Path]:
    """Return all .wav files under input_dir (optionally recursive)."""
    pattern = "**/*.wav" if recursive else "*.wav"
    return sorted(input_dir.glob(pattern))


def run_pipeline(args: argparse.Namespace) -> None:
    """Main entry point for the preprocessing pipeline.

    Args:
        args: Parsed CLI arguments (see preprocess.py).
    """
    input_dir: Path = args.input_dir
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Optional: download from Cloudflare R2 before processing
    # ------------------------------------------------------------------
    r2_bucket = getattr(args, "r2_bucket", None)
    if r2_bucket:
        from .r2_fetcher import R2Fetcher

        tmp_dir = Path(tempfile.mkdtemp(prefix="asr_r2_"))
        print(f"Fetching data from R2 bucket '{r2_bucket}' into {tmp_dir} …")

        fetcher = R2Fetcher(
            endpoint_url=args.r2_endpoint,
            bucket=r2_bucket,
            access_key_id=getattr(args, "r2_access_key_id", None)
                          or os.environ.get("R2_ACCESS_KEY_ID"),
            secret_access_key=getattr(args, "r2_secret_access_key", None)
                              or os.environ.get("R2_SECRET_ACCESS_KEY"),
        )
        fetcher.download_wav_files(
            prefix=getattr(args, "r2_prefix", ""),
            local_dir=tmp_dir,
            workers=getattr(args, "workers", 4),
        )
        input_dir = tmp_dir

    # ------------------------------------------------------------------
    # Discover input files
    # ------------------------------------------------------------------
    wav_files = discover_wav_files(input_dir, getattr(args, "recursive", False))
    if not wav_files:
        print(f"No WAV files found in {input_dir}")
        return

    print(f"Found {len(wav_files)} WAV file(s) in {input_dir}")

    # ------------------------------------------------------------------
    # Build processor
    # ------------------------------------------------------------------
    config = ProcessingConfig(
        target_sr=getattr(args, "sample_rate", 16000),
        normalize=getattr(args, "normalize", True),
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        chunk_long_audio=getattr(args, "chunk_long_audio", False),
        vad_aggressiveness=getattr(args, "vad_aggressiveness", None),
    )
    processor = AudioProcessor(config)

    # ------------------------------------------------------------------
    # Parallel processing — processor now returns List[ProcessingResult]
    # ------------------------------------------------------------------
    manifest_entries: List[Tuple[Path, int]] = []
    n_skipped = 0

    def _process(wav_path: Path):
        return wav_path, processor.process(wav_path, output_dir)

    workers: int = getattr(args, "workers", 4)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process, f): f for f in wav_files}
        with tqdm(total=len(wav_files), unit="file", desc="Preprocessing") as pbar:
            for future in as_completed(futures):
                wav_path, results = future.result()
                for result in results:
                    if result.success:
                        manifest_entries.append(
                            (result.output_path, result.num_samples)
                        )
                    else:
                        n_skipped += 1
                        pbar.write(f"  [skip] {wav_path.name}: {result.error}")
                pbar.update(1)

    n_ok = len(manifest_entries)
    print(f"\nClips written: {n_ok}  |  Skipped: {n_skipped}")

    if not manifest_entries:
        print("No files were processed successfully — no manifests written.")
        return

    print("Writing manifests …")
    writer = ManifestWriter(output_dir, valid_percent=args.valid_percent)
    writer.write(manifest_entries, root_dir=output_dir)
    print("Done.")
