"""
fourier.py — Discrete Fourier Transform decomposition / reconstruction.

Connection between Continuous Fourier Series and the Discrete Fourier Transform
-------------------------------------------------------------------------------
A periodic continuous signal x(t) of period T can be written as a Fourier series

        x(t) = Σ_{k=-∞}^{∞}  c_k · exp( j · 2π · k · t / T )

with coefficients

        c_k = (1/T) · ∫_0^T x(t) · exp( -j · 2π · k · t / T ) dt.

If we sample x(t) at N uniformly spaced instants t_n = n·T/N (n = 0..N-1) and
approximate the integral by a Riemann sum, we obtain

        c_k ≈ (1/N) · Σ_{n=0}^{N-1} x[n] · exp( -j · 2π · k · n / N )
            = (1/N) · X[k]                                    (DFT, normalized)

where X[k] is exactly the Discrete Fourier Transform.  Therefore each DFT
bin X[k] is a scaled estimate of the k-th Fourier-series coefficient and
encodes both the amplitude (|X[k]|) and the phase (∠X[k]) of the sinusoid

        s_k(t) = (2/N) · |X[k]| · cos( 2π·f_k·t + ∠X[k] )

at frequency f_k = k · f_s / N (where f_s is the sample rate).  The inverse
DFT reconstructs the signal *exactly* (numerical round-off aside), which is
the discrete analogue of the synthesis equation of the Fourier series.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np


# ---------------------------------------------------------------------------
# Forward / inverse transform
# ---------------------------------------------------------------------------
def compute_fft(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Real-input FFT.  Returns (frequencies in Hz, complex spectrum)."""
    y = np.asarray(y, dtype=np.float64).ravel()
    spectrum = np.fft.rfft(y)
    freqs = np.fft.rfftfreq(y.size, d=1.0 / sr)
    return freqs, spectrum


def reconstruct(spectrum: np.ndarray, n: int) -> np.ndarray:
    """Inverse real FFT producing an n-sample time-domain signal."""
    return np.fft.irfft(spectrum, n=n).astype(np.float32)


# ---------------------------------------------------------------------------
# Spectral filtering — remove or keep frequency ranges
# ---------------------------------------------------------------------------
def filter_spectrum(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    ranges: Iterable[tuple[float, float]],
    mode: Literal["remove", "keep"] = "remove",
) -> np.ndarray:
    """Zero-out (or solo) bins whose frequency falls inside any (lo, hi) range."""
    spectrum = spectrum.copy()
    mask = np.zeros_like(freqs, dtype=bool)
    for lo, hi in ranges:
        if hi < lo:
            lo, hi = hi, lo
        mask |= (freqs >= lo) & (freqs <= hi)

    if mode == "remove":
        spectrum[mask] = 0.0
    elif mode == "keep":
        spectrum[~mask] = 0.0
    else:
        raise ValueError(f"Unknown mode: {mode!r}")
    return spectrum


# ---------------------------------------------------------------------------
# Reconstruction error metrics
# ---------------------------------------------------------------------------
@dataclass
class ErrorMetrics:
    rmse: float
    max_abs: float
    snr_db: float

    def as_dict(self) -> dict[str, float]:
        return {"RMSE": self.rmse, "Max |error|": self.max_abs, "SNR (dB)": self.snr_db}


def reconstruction_error(y: np.ndarray, y_rec: np.ndarray) -> ErrorMetrics:
    """RMSE, peak absolute error, and signal-to-noise ratio in dB."""
    n = min(len(y), len(y_rec))
    y = np.asarray(y[:n], dtype=np.float64)
    y_rec = np.asarray(y_rec[:n], dtype=np.float64)
    err = y - y_rec

    rmse = float(np.sqrt(np.mean(err * err)))
    max_abs = float(np.max(np.abs(err))) if err.size else 0.0

    sig_power = float(np.mean(y * y))
    err_power = float(np.mean(err * err))
    if err_power <= 0 or sig_power <= 0:
        snr_db = float("inf") if err_power == 0 else float("-inf")
    else:
        snr_db = 10.0 * float(np.log10(sig_power / err_power))

    return ErrorMetrics(rmse=rmse, max_abs=max_abs, snr_db=snr_db)


# ---------------------------------------------------------------------------
# Top-K dominant components — "represent each component as a waveform"
# ---------------------------------------------------------------------------
@dataclass
class Component:
    freq_hz: float
    amplitude: float          # peak amplitude of the real sinusoid
    phase_rad: float
    bin_index: int


def top_k_components(
    spectrum: np.ndarray,
    freqs: np.ndarray,
    k: int = 10,
    min_freq: float = 20.0,
) -> list[Component]:
    """Return the k strongest (freq, amplitude, phase) sinusoids.

    Amplitude follows the Fourier-series synthesis: a_k = 2·|X[k]| / N
    (the DC bin and Nyquist bin do not get the factor of two).
    """
    n_time = 2 * (len(spectrum) - 1)  # length of the original real signal
    mag = np.abs(spectrum)

    # Ignore DC and any bin below the audible floor.
    valid = freqs >= max(min_freq, freqs[1] if len(freqs) > 1 else 0.0)
    candidate_idx = np.where(valid)[0]
    if candidate_idx.size == 0:
        return []

    order = candidate_idx[np.argsort(mag[candidate_idx])[::-1]]
    chosen = order[:k]

    components: list[Component] = []
    for idx in chosen:
        is_edge = (idx == 0) or (idx == len(spectrum) - 1 and n_time % 2 == 0)
        scale = 1.0 / n_time if is_edge else 2.0 / n_time
        amp = float(mag[idx] * scale)
        phase = float(np.angle(spectrum[idx]))
        components.append(
            Component(freq_hz=float(freqs[idx]), amplitude=amp, phase_rad=phase, bin_index=int(idx))
        )
    return components


def synth_component(comp: Component, t: np.ndarray) -> np.ndarray:
    """Synthesize a single Fourier component over time vector t (seconds)."""
    return comp.amplitude * np.cos(2.0 * np.pi * comp.freq_hz * t + comp.phase_rad)


def synth_tone(freq_hz: float, duration_s: float, sr: int, amp: float = 0.3) -> np.ndarray:
    """Pure sinusoid tone for the 'play any frequency' feature."""
    t = np.arange(int(duration_s * sr)) / sr
    y = amp * np.sin(2.0 * np.pi * freq_hz * t)
    # 5 ms linear fade in/out to avoid clicks
    fade = max(1, int(0.005 * sr))
    env = np.ones_like(y)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    return (y * env).astype(np.float32)


# ---------------------------------------------------------------------------
# Plot-friendly downsampling for very long spectra
# ---------------------------------------------------------------------------
def decimate_for_plot(
    freqs: np.ndarray, magnitude: np.ndarray, max_points: int = 4000
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce a long spectrum to ~max_points by max-pooling so peaks survive."""
    n = len(freqs)
    if n <= max_points:
        return freqs, magnitude
    factor = int(np.ceil(n / max_points))
    trimmed = (n // factor) * factor
    f = freqs[:trimmed].reshape(-1, factor).mean(axis=1)
    m = magnitude[:trimmed].reshape(-1, factor).max(axis=1)
    return f, m
