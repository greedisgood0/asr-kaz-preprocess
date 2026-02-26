"""Core audio preprocessing logic for SSL (wav2vec 2.0 / HuBERT)."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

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
    """Maximum clip duration in seconds. Longer clips are skipped unless
    chunk_long_audio is True, in which case they are split into chunks."""

    chunk_long_audio: bool = False
    """Split audio longer than max_duration into max_duration-length chunks
    instead of discarding the file."""

    vad_aggressiveness: Optional[int] = None
    """WebRTC VAD aggressiveness 0–3 to filter non-speech (music, noise).
    None disables VAD entirely. Recommended value for music filtering: 2."""


@dataclass
class ProcessingResult:
    """Result returned after processing a single audio segment or chunk."""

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
    4. (Optional) Apply VAD to extract speech-only segments
    5. (Optional) Split segments longer than max_duration into chunks
    6. Filter each piece by duration (min / max)
    7. Peak-normalize (optional)
    8. Save as 16-bit PCM WAV

    Returns a list of ProcessingResult — one entry per saved clip.
    """

    def __init__(self, config: ProcessingConfig) -> None:
        self.config = config
        self._vad = None
        if config.vad_aggressiveness is not None:
            from .vad import VadFilter
            self._vad = VadFilter(config.vad_aggressiveness, config.target_sr)

    def process(self, input_path: Path, output_dir: Path) -> List[ProcessingResult]:
        """Process a single WAV file and write results to output_dir.

        Returns a list with one ProcessingResult per saved clip.  On failure
        the list contains a single unsuccessful result with an error message.
        """
        try:
            audio, sr = self._load(input_path)
            audio = self._to_mono(audio)
            audio = self._resample(audio, sr)

            # --- VAD: split into speech segments, or treat whole file as one ---
            if self._vad is not None:
                raw_segments = self._vad.get_speech_segments(audio)
                if not raw_segments:
                    return [ProcessingResult(
                        success=False,
                        error="VAD found no speech segments",
                    )]
            else:
                raw_segments = [audio]

            # --- Build (audio_chunk, output_stem) pairs ---
            named: List[Tuple[np.ndarray, str]] = []
            stem = input_path.stem
            n_segs = len(raw_segments)

            for seg_idx, segment in enumerate(raw_segments):
                chunks = self._maybe_chunk(segment)
                n_chunks = len(chunks)
                for chunk_idx, chunk in enumerate(chunks):
                    name = self._build_name(stem, seg_idx, n_segs, chunk_idx, n_chunks)
                    named.append((chunk, name))

            # --- Filter, normalize, save ---
            results: List[ProcessingResult] = []
            for chunk_audio, name in named:
                duration = len(chunk_audio) / self.config.target_sr
                if not self._check_duration(duration):
                    continue

                if self.config.normalize:
                    chunk_audio = self._peak_normalize(chunk_audio)

                out_path = output_dir / f"{name}.wav"
                self._save(chunk_audio, out_path)
                results.append(ProcessingResult(
                    success=True,
                    output_path=out_path,
                    num_samples=len(chunk_audio),
                    duration=duration,
                ))

            if not results:
                return [ProcessingResult(
                    success=False,
                    error="no valid segments after VAD/duration filtering",
                )]
            return results

        except Exception as exc:  # noqa: BLE001
            return [ProcessingResult(success=False, error=str(exc))]

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _maybe_chunk(self, audio: np.ndarray) -> List[np.ndarray]:
        """Split audio into max_duration chunks if chunking is enabled."""
        duration = len(audio) / self.config.target_sr
        if not self.config.chunk_long_audio or duration <= self.config.max_duration:
            return [audio]
        chunk_size = int(self.config.max_duration * self.config.target_sr)
        return [audio[i: i + chunk_size] for i in range(0, len(audio), chunk_size)]

    @staticmethod
    def _build_name(
        stem: str,
        seg_idx: int,
        n_segs: int,
        chunk_idx: int,
        n_chunks: int,
    ) -> str:
        """Build an output filename stem based on how many segments/chunks exist."""
        has_segs = n_segs > 1
        has_chunks = n_chunks > 1
        if has_segs and has_chunks:
            return f"{stem}_seg{seg_idx}_chunk{chunk_idx}"
        if has_segs:
            return f"{stem}_seg{seg_idx}"
        if has_chunks:
            return f"{stem}_chunk{chunk_idx}"
        return stem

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
