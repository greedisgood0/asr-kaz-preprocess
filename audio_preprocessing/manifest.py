"""Fairseq-compatible TSV manifest writer for SSL training.

Manifest format (wav2vec 2.0 / HuBERT):
  Line 1  : <root_dir>
  Line 2+ : <relative_path>\t<num_samples>

Example:
  /data/processed
  speaker1/utt001.wav\t24000
  speaker1/utt002.wav\t32000
  ...
"""

import random
from pathlib import Path
from typing import List, Tuple


class ManifestWriter:
    """Splits processed audio entries into train/valid sets and writes TSV manifests."""

    def __init__(self, output_dir: Path, valid_percent: float = 0.01) -> None:
        if not 0.0 < valid_percent < 1.0:
            raise ValueError(f"valid_percent must be in (0, 1), got {valid_percent}")
        self.output_dir = output_dir
        self.valid_percent = valid_percent

    def write(
        self,
        entries: List[Tuple[Path, int]],
        root_dir: Path,
        seed: int = 42,
    ) -> None:
        """Shuffle entries, split into train/valid, and write both TSV files.

        Args:
            entries:  List of (absolute_audio_path, num_samples) tuples.
            root_dir: Root directory that audio paths are relative to.
            seed:     Random seed for reproducible splits.
        """
        rng = random.Random(seed)
        shuffled = list(entries)
        rng.shuffle(shuffled)

        n_valid = max(1, int(len(shuffled) * self.valid_percent))
        valid_entries = shuffled[:n_valid]
        train_entries = shuffled[n_valid:]

        self._write_split("train.tsv", train_entries, root_dir)
        self._write_split("valid.tsv", valid_entries, root_dir)

    def _write_split(
        self,
        filename: str,
        entries: List[Tuple[Path, int]],
        root_dir: Path,
    ) -> None:
        manifest_path = self.output_dir / filename
        with manifest_path.open("w", encoding="utf-8") as fh:
            fh.write(str(root_dir) + "\n")
            for audio_path, num_samples in entries:
                rel = audio_path.relative_to(root_dir)
                fh.write(f"{rel}\t{num_samples}\n")
        print(f"  {filename}: {len(entries)} entries  →  {manifest_path}")
