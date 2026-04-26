"""audio_io.py — load any audio format via librosa and serialize to WAV bytes."""

from __future__ import annotations

import io

import librosa
import numpy as np
import soundfile as sf


def load_audio(file_like, target_sr: int | None = None, max_seconds: float | None = 30.0):
    """Load mono audio from a path or file-like object.

    Returns (y: float32 array in [-1, 1], sr: int).
    Long files are clipped to `max_seconds` to keep the FFT responsive.
    """
    y, sr = librosa.load(file_like, sr=target_sr, mono=True)
    if max_seconds is not None and len(y) > int(max_seconds * sr):
        y = y[: int(max_seconds * sr)]
    # Normalize to avoid clipping in the player
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0:
        y = y / peak * 0.98
    return y.astype(np.float32), int(sr)


def to_wav_bytes(y: np.ndarray, sr: int) -> bytes:
    """Serialize a mono float array to in-memory 16-bit PCM WAV."""
    buf = io.BytesIO()
    y = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()
