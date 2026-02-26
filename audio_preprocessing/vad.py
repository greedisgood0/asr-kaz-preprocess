"""Voice Activity Detection using WebRTC VAD to filter non-speech audio."""

from typing import List

import numpy as np
import webrtcvad


class VadFilter:
    """Extract speech segments from audio using Google's WebRTC VAD.

    Useful for removing background music, noise, or prolonged silence
    before feeding audio into an ASR preprocessing pipeline.

    Aggressiveness levels (0–3):
      0 — least aggressive: keeps more audio, may retain some non-speech
      1 — moderate
      2 — balanced (recommended for music filtering)
      3 — most aggressive: only keeps clear speech, may clip edges
    """

    FRAME_MS: int = 30       # Frame size (ms). Must be 10, 20, or 30.
    PADDING_MS: int = 300    # Padding added around each speech region (ms).

    def __init__(self, aggressiveness: int = 2, sample_rate: int = 16000) -> None:
        if aggressiveness not in (0, 1, 2, 3):
            raise ValueError("aggressiveness must be 0, 1, 2, or 3")
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError("sample_rate must be 8000, 16000, 32000, or 48000")

        self.vad = webrtcvad.Vad(aggressiveness)
        self.sample_rate = sample_rate
        self.frame_length = int(sample_rate * self.FRAME_MS / 1000)
        self.padding_frames = self.PADDING_MS // self.FRAME_MS

    def get_speech_segments(self, audio: np.ndarray) -> List[np.ndarray]:
        """Return a list of numpy arrays, each containing a speech segment.

        Args:
            audio: Float32 mono audio array normalised to [-1.0, 1.0].

        Returns:
            List of float32 numpy arrays representing speech regions.
            Returns empty list if no speech is detected.
        """
        # webrtcvad requires 16-bit PCM bytes
        pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)

        n_frames = len(pcm) // self.frame_length
        if n_frames == 0:
            return []

        pcm_trimmed = pcm[: n_frames * self.frame_length]

        # Label each frame as speech (True) or non-speech (False)
        speech_flags: List[bool] = []
        for i in range(n_frames):
            frame = pcm_trimmed[i * self.frame_length : (i + 1) * self.frame_length]
            try:
                is_speech = self.vad.is_speech(frame.tobytes(), self.sample_rate)
            except Exception:
                is_speech = False
            speech_flags.append(is_speech)

        # Expand speech regions by padding_frames on each side
        padded = list(speech_flags)
        for i, flag in enumerate(speech_flags):
            if flag:
                lo = max(0, i - self.padding_frames)
                hi = min(n_frames, i + self.padding_frames + 1)
                for j in range(lo, hi):
                    padded[j] = True

        # Collect contiguous speech segments
        segments: List[np.ndarray] = []
        in_speech = False
        start = 0
        for i, flag in enumerate(padded):
            if flag and not in_speech:
                start = i * self.frame_length
                in_speech = True
            elif not flag and in_speech:
                segments.append(audio[start : i * self.frame_length])
                in_speech = False
        if in_speech:
            segments.append(audio[start:])

        return segments
