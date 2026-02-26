"""Pipeline orchestration: discover WAV files, process in parallel, write manifests."""

import argparse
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

    wav_files = discover_wav_files(input_dir, getattr(args, "recursive", False))
    if not wav_files:
        print(f"No WAV files found in {input_dir}")
        return

    print(f"Found {len(wav_files)} WAV file(s) in {input_dir}")

    config = ProcessingConfig(
        target_sr=args.sample_rate,
        normalize=getattr(args, "normalize", True),
        min_duration=args.min_duration,
        max_duration=args.max_duration,
    )
    processor = AudioProcessor(config)

    manifest_entries: List[Tuple[Path, int]] = []
    skipped_messages: List[str] = []

    def _process(wav_path: Path) -> Tuple[Path, object]:
        return wav_path, processor.process(wav_path, output_dir)

    workers: int = getattr(args, "workers", 4)
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_process, f): f for f in wav_files}
        with tqdm(total=len(wav_files), unit="file", desc="Preprocessing") as pbar:
            for future in as_completed(futures):
                wav_path, result = future.result()
                if result.success:
                    manifest_entries.append((result.output_path, result.num_samples))
                else:
                    msg = f"{wav_path.name}: {result.error}"
                    skipped_messages.append(msg)
                    pbar.write(f"  [skip] {msg}")
                pbar.update(1)

    n_ok = len(manifest_entries)
    n_skip = len(skipped_messages)
    print(f"\nProcessed: {n_ok}  |  Skipped: {n_skip}")

    if not manifest_entries:
        print("No files were processed successfully — no manifests written.")
        return

    print("Writing manifests …")
    writer = ManifestWriter(output_dir, valid_percent=args.valid_percent)
    writer.write(manifest_entries, root_dir=output_dir)
    print("Done.")
