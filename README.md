# Oscilloscope Laboratory

A Fourier-analysis lab for real music — built for **PHC202 Programming Exercise 2**.

Upload any `.wav / .mp3 / .aac / .flac / .ogg`, then:

1. **Decompose** the recording into its DFT components.
2. View the **top‑K dominant sinusoids** as their own waveforms (Fourier‑series style).
3. **Reconstruct** the signal and audit the error (RMSE / SNR).
4. **Remove** or **solo** any frequency band — listen to the result, download the WAV.
5. **Synthesize** any pure tone.

---

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

> MP3 / AAC decoding requires `ffmpeg` on the system PATH.
> Windows: `winget install Gyan.FFmpeg` · macOS: `brew install ffmpeg` · Linux: `apt install ffmpeg`.

## Deploy on Streamlit Community Cloud (free public link)

1. Push this folder to a **public GitHub repository** (e.g. `phc202_assignment`).
2. Go to <https://share.streamlit.io> → **New app**.
3. Pick the repo, branch `main`, main file `app.py`. Click **Deploy**.
4. Streamlit Cloud will read:
   - `requirements.txt` — Python packages
   - `packages.txt` — system packages (`ffmpeg`, `libsndfile1`)
   - `.streamlit/config.toml` — theme
5. Share the resulting `https://<your-app>.streamlit.app` URL with your professor.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit UI — *Oscilloscope Laboratory* |
| `fourier.py` | DFT, IDFT, spectral filtering, top‑K decomposition, error metrics |
| `audio_io.py` | Audio loading (librosa) + WAV serialization (soundfile) |
| `requirements.txt` | Python dependencies |
| `packages.txt` | System dependencies for Streamlit Cloud |
| `.streamlit/config.toml` | Theme |

## Theory in one paragraph

Sampling a periodic continuous signal `x(t)` at `N` uniform instants and turning the
Fourier‑series integral into a Riemann sum gives `c_k ≈ X[k]/N`, where
`X[k] = Σ x[n]·exp(−j 2π k n / N)` is the DFT. Each bin therefore *is* a
discrete Fourier‑series coefficient (amplitude `2|X[k]|/N`, phase `∠X[k]`,
frequency `k·fs/N`). The inverse DFT reconstructs `x[n]` exactly — which is
the synthesis equation, and exactly what the *Reconstruction Audit* panel
verifies numerically.
