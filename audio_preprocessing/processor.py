"""Core audio preprocessing logic for SSL (wav2vec 2.0 / HuBERT)."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import soundfile as sf
import librosa


@dataclass
class ProcessingConfig:
    """Configuration for the audio preprocessing pipeline."""

    target_sr: int = 16000
    """Target sample rate in Hz. wav2vec 2.0 and HuBERT expect 16 kHz."""

    normalize: bool = True
    """Apply peak normalization so the loudest sample reaches ±1.0."""

    min_duration: float = 1.0
    """Minimum clip duration in seconds. Shorter clips are skipped."""

    max_duration: float = 30.0
    """Maximum clip duration in seconds. Longer clips are skipped."""


@dataclass
class ProcessingResult:
    """Result returned after processing a single audio file."""

    success: bool
    output_path: Optional[Path] = None
    num_samples: int = 0
    duration: float = 0.0
    error: Optional[str] = None


class AudioProcessor:
    """Preprocesses WAV files for SSL model training.

    Steps applied to each file:
    1. Load as float32
    2. Convert to mono (average channels)
    3. Resample to target_sr
    4. Filter by duration (min / max)
    5. Peak-normalize (optional)
    6. Save as 16-bit PCM WAV
    """

    def __init__(self, config: ProcessingConfig) -> None:
        self.config = config

    def process(self, input_path: Path, output_dir: Path) -> ProcessingResult:
        """Process a single WAV file and write the result to output_dir."""
        try:
            audio, sr = self._load(input_path)
            audio = self._to_mono(audio)
            audio = self._resample(audio, sr)

            duration = len(audio) / self.config.target_sr
            if not self._check_duration(duration):
                return ProcessingResult(
                    success=False,
                    error=(
                        f"duration {duration:.2f}s outside"
                        f" [{self.config.min_duration}, {self.config.max_duration}]"
                    ),
                )

            if self.config.normalize:
                audio = self._peak_normalize(audio)

            output_path = output_dir / input_path.name
            self._save(audio, output_path)

            return ProcessingResult(
                success=True,
                output_path=output_path,
                num_samples=len(audio),
                duration=duration,
            )

        except Exception as exc:  # noqa: BLE001
            return ProcessingResult(success=False, error=str(exc))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self, path: Path) -> Tuple[np.ndarray, int]:
        audio, sr = sf.read(str(path), dtype="float32", always_2d=False)
        return audio, sr

    def _to_mono(self, audio: np.ndarray) -> np.ndarray:
        if audio.ndim == 2:
            return audio.mean(axis=1)
        return audio

    def _resample(self, audio: np.ndarray, src_sr: int) -> np.ndarray:
        if src_sr == self.config.target_sr:
            return audio
        return librosa.resample(
            audio, orig_sr=src_sr, target_sr=self.config.target_sr
        )

    def _check_duration(self, duration: float) -> bool:
        return self.config.min_duration <= duration <= self.config.max_duration

    def _peak_normalize(self, audio: np.ndarray) -> np.ndarray:
        peak = np.abs(audio).max()
        if peak > 0.0:
            return audio / peak
        return audio

    def _save(self, audio: np.ndarray, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), audio, self.config.target_sr, subtype="PCM_16")
