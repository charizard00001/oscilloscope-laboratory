"""
app.py — Oscilloscope Laboratory
A Fourier analysis lab for real music.  Built for PHC202 Programming Exercise 2.
"""

from __future__ import annotations

import io

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from audio_io import load_audio, to_wav_bytes
from fourier import (
    Component,
    compute_fft,
    decimate_for_plot,
    filter_spectrum,
    reconstruct,
    reconstruction_error,
    synth_component,
    synth_tone,
    top_k_components,
)

# ---------------------------------------------------------------------------
# Page config & global aesthetics
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Oscilloscope Laboratory · Fourier Analysis of Real Music",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Aesthetic palette — committed to a single direction.
PAPER = "#F4EFE6"     # warm cream
INK = "#1A2238"       # deep navy ink
SIGNAL = "#D94B1F"    # vermillion / signal-orange accent
SOFT = "#7A6E5C"      # graphite annotation
HAIR = "#1A2238"      # hairline rules

# Matplotlib styling to match the page.
mpl.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.linewidth": 0.8,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "monospace",
    "font.monospace": ["JetBrains Mono", "IBM Plex Mono", "Menlo", "Consolas", "monospace"],
    "axes.titleweight": "regular",
    "grid.color": INK,
    "grid.linewidth": 0.3,
    "grid.alpha": 0.15,
})


CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,800&family=JetBrains+Mono:wght@300;400;600&display=swap');

html, body, [data-testid="stAppViewContainer"] {{
    background:
        radial-gradient(circle at 12% 8%, rgba(217,75,31,0.06), transparent 38%),
        radial-gradient(circle at 88% 92%, rgba(26,34,56,0.05), transparent 42%),
        repeating-linear-gradient(0deg, rgba(26,34,56,0.025) 0 1px, transparent 1px 26px),
        {PAPER};
    color: {INK};
}}

[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stToolbar"] {{ right: 1rem; }}

[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #EDE5D2 0%, #E4DAC1 100%);
    border-right: 1px solid {INK};
}}
[data-testid="stSidebar"] * {{ font-family: 'JetBrains Mono', monospace; }}

/* Type system */
html, body, .stMarkdown p, .stMarkdown li, label, .stTextInput, .stNumberInput,
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
    font-family: 'JetBrains Mono', 'IBM Plex Mono', Menlo, monospace;
    color: {INK};
}}

h1, h2, h3, h4 {{
    font-family: 'Fraunces', Georgia, serif !important;
    font-weight: 800 !important;
    letter-spacing: -0.01em;
    color: {INK};
}}

h1 {{ font-size: clamp(2.2rem, 4.6vw, 3.6rem) !important; line-height: 1; }}
h2 {{ font-size: 1.45rem !important; margin-top: 1.5rem !important; }}
h3 {{ font-size: 1.1rem !important; text-transform: uppercase; letter-spacing: 0.12em; }}

/* Masthead */
.masthead {{
    border-top: 2px solid {INK};
    border-bottom: 1px solid {INK};
    padding: 1.4rem 0 1rem 0;
    margin-bottom: 1.6rem;
    display: grid;
    grid-template-columns: auto 1fr auto;
    gap: 1.4rem;
    align-items: end;
}}
.masthead .vol {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.22em;
    color: {SOFT};
    writing-mode: vertical-rl;
    transform: rotate(180deg);
    border-left: 1px solid {INK};
    padding-left: 0.45rem;
}}
.masthead .title h1 {{ margin: 0 !important; }}
.masthead .title .deck {{
    font-family: 'Fraunces', serif;
    font-style: italic;
    font-weight: 400;
    font-size: 1.05rem;
    color: {SOFT};
    margin-top: 0.35rem;
    max-width: 60ch;
}}
.masthead .seal {{
    text-align: right;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    line-height: 1.5;
    color: {SOFT};
    text-transform: uppercase;
    letter-spacing: 0.18em;
}}
.masthead .seal .glyph {{
    display: inline-block;
    width: 38px; height: 38px;
    border: 1.5px solid {INK};
    border-radius: 50%;
    text-align: center;
    line-height: 36px;
    color: {SIGNAL};
    font-size: 1.2rem;
    margin-bottom: 0.4rem;
}}

/* Section headers with running annotation */
.section-tag {{
    display: flex;
    align-items: baseline;
    gap: 0.8rem;
    border-bottom: 1px solid {INK};
    padding-bottom: 0.4rem;
    margin: 1.6rem 0 0.9rem 0;
}}
.section-tag .num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: {SIGNAL};
    letter-spacing: 0.16em;
}}
.section-tag .name {{
    font-family: 'Fraunces', serif;
    font-weight: 800;
    font-size: 1.25rem;
    color: {INK};
}}
.section-tag .dots {{ flex: 1; border-bottom: 1px dotted {SOFT}; transform: translateY(-4px); }}
.section-tag .meta {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: {SOFT};
    text-transform: uppercase;
    letter-spacing: 0.16em;
}}

.lede {{
    font-family: 'Fraunces', serif;
    font-style: italic;
    font-size: 1.05rem;
    color: {INK};
    border-left: 2px solid {SIGNAL};
    padding-left: 0.8rem;
    margin: 0.4rem 0 1.2rem 0;
    max-width: 64ch;
}}

/* Cards / panels */
.panel {{
    background: rgba(255,255,255,0.55);
    border: 1px solid {INK};
    padding: 1rem 1.1rem;
    position: relative;
}}
.panel::before {{
    content: attr(data-label);
    position: absolute;
    top: -0.6rem; left: 0.8rem;
    background: {PAPER};
    padding: 0 0.4rem;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: {SIGNAL};
}}

/* Streamlit metrics */
[data-testid="stMetric"] {{
    background: rgba(255,255,255,0.55);
    border: 1px solid {INK};
    padding: 0.8rem 1rem;
}}
[data-testid="stMetricLabel"] {{
    text-transform: uppercase;
    letter-spacing: 0.18em;
    font-size: 0.7rem !important;
    color: {SOFT} !important;
}}
[data-testid="stMetricValue"] {{
    font-family: 'Fraunces', serif !important;
    font-weight: 800 !important;
    color: {INK} !important;
}}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
    background: {INK};
    color: {PAPER};
    border: 1px solid {INK};
    border-radius: 0;
    font-family: 'JetBrains Mono', monospace;
    text-transform: uppercase;
    letter-spacing: 0.18em;
    font-size: 0.72rem;
    padding: 0.55rem 1.1rem;
    transition: transform 0.15s ease, background 0.15s ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
    background: {SIGNAL};
    color: {PAPER};
    border-color: {SIGNAL};
    transform: translate(-1px,-1px);
    box-shadow: 3px 3px 0 {INK};
}}

/* Sliders */
[data-testid="stSlider"] [role="slider"] {{
    background: {SIGNAL} !important;
    border: 2px solid {INK} !important;
}}
[data-testid="stSlider"] > div > div > div > div {{ background: {INK} !important; }}

/* Tabs */
[data-baseweb="tab-list"] {{
    gap: 0;
    border-bottom: 1px solid {INK};
}}
[data-baseweb="tab"] {{
    background: transparent;
    border: 1px solid {INK};
    border-bottom: none;
    border-radius: 0;
    margin-right: -1px;
    padding: 0.5rem 1.2rem;
    font-family: 'JetBrains Mono', monospace !important;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    font-size: 0.72rem !important;
    color: {INK};
}}
[aria-selected="true"][data-baseweb="tab"] {{
    background: {INK};
    color: {PAPER};
}}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {{
    background: rgba(255,255,255,0.4);
    border: 1.5px dashed {INK};
    border-radius: 0;
}}

/* Inputs */
input, textarea, .stNumberInput input, .stTextInput input {{
    background: rgba(255,255,255,0.6) !important;
    border: 1px solid {INK} !important;
    border-radius: 0 !important;
    color: {INK} !important;
    font-family: 'JetBrains Mono', monospace !important;
}}

/* Audio player tweak */
audio {{ width: 100%; filter: sepia(0.15) hue-rotate(-10deg); }}

/* Footer colophon */
.colophon {{
    margin-top: 3rem;
    padding-top: 1rem;
    border-top: 2px solid {INK};
    display: flex;
    justify-content: space-between;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: {SOFT};
    text-transform: uppercase;
    letter-spacing: 0.18em;
}}

/* Hide Streamlit chrome we don't want */
#MainMenu, footer, header [data-testid="stStatusWidget"] {{ visibility: hidden; }}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def section(num: str, name: str, meta: str = ""):
    st.markdown(
        f'<div class="section-tag"><span class="num">§ {num}</span>'
        f'<span class="name">{name}</span><span class="dots"></span>'
        f'<span class="meta">{meta}</span></div>',
        unsafe_allow_html=True,
    )


def fig_blank(width=10, height=2.4):
    fig, ax = plt.subplots(figsize=(width, height), dpi=110)
    ax.tick_params(direction="in", length=3)
    return fig, ax


def plot_waveform(y: np.ndarray, sr: int, title: str, color: str = INK) -> plt.Figure:
    fig, ax = fig_blank(height=2.2)
    t = np.arange(len(y)) / sr
    # Decimate for plotting if huge
    if len(y) > 8000:
        step = len(y) // 8000
        t, y_p = t[::step], y[::step]
    else:
        y_p = y
    ax.plot(t, y_p, color=color, linewidth=0.6)
    ax.axhline(0, color=INK, linewidth=0.4, alpha=0.4)
    ax.set_xlabel("time · seconds")
    ax.set_ylabel("amplitude")
    ax.set_title(title, loc="left", pad=8)
    ax.set_xlim(t[0], t[-1])
    fig.tight_layout()
    return fig


def plot_spectrum(freqs: np.ndarray, mag: np.ndarray, title: str,
                  highlights: list[Component] | None = None) -> plt.Figure:
    fig, ax = fig_blank(height=3.0)
    f, m = decimate_for_plot(freqs, mag, max_points=3000)
    # Convert to dB for readability
    m_db = 20 * np.log10(np.maximum(m, 1e-9) / max(m.max(), 1e-9))
    ax.fill_between(f, m_db, -120, color=INK, alpha=0.08, linewidth=0)
    ax.plot(f, m_db, color=INK, linewidth=0.6)
    if highlights:
        for c in highlights:
            ax.axvline(c.freq_hz, color=SIGNAL, alpha=0.55, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlim(20, max(20, freqs[-1]))
    ax.set_ylim(-90, 5)
    ax.set_xlabel("frequency · Hz  (log)")
    ax.set_ylabel("magnitude · dB")
    ax.set_title(title, loc="left", pad=8)
    ax.grid(True, which="both", axis="x")
    fig.tight_layout()
    return fig


def plot_components(components: list[Component], sr: int, dur: float = 0.02) -> plt.Figure:
    """Small-multiples grid: each top component as its own sinusoid."""
    n = len(components)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(10, 1.0 * rows + 0.6), dpi=110,
                             facecolor=PAPER, sharex=True)
    axes = np.atleast_2d(axes).ravel()
    t = np.linspace(0, dur, int(dur * sr), endpoint=False)
    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis("off"); continue
        c = components[i]
        ax.plot(t * 1000, synth_component(c, t), color=SIGNAL, linewidth=0.9)
        ax.axhline(0, color=INK, linewidth=0.4, alpha=0.4)
        ax.set_facecolor(PAPER)
        ax.set_ylim(-c.amplitude * 1.4 - 1e-6, c.amplitude * 1.4 + 1e-6)
        ax.tick_params(labelleft=False, labelbottom=(i >= n - cols), length=2)
        ax.set_title(f"#{i+1:02d}  ·  {c.freq_hz:>8.1f} Hz  ·  amp {c.amplitude:.4f}",
                     loc="left", fontsize=8, color=INK, pad=2)
        for spine in ax.spines.values():
            spine.set_color(INK); spine.set_linewidth(0.6)
    axes[-1].set_xlabel("time · ms")
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Sidebar — input controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"<div style='font-family:Fraunces,serif;font-weight:800;font-size:1.4rem;"
                f"line-height:1;color:{INK};'>OSCILLOSCOPE<br/>LABORATORY</div>",
                unsafe_allow_html=True)
    st.markdown(f"<div style='color:{SOFT};font-size:0.7rem;letter-spacing:0.2em;"
                f"text-transform:uppercase;margin:0.4rem 0 1.4rem 0;'>"
                f"Issue 02 · Fourier Analysis</div>", unsafe_allow_html=True)

    st.markdown("**01 · Specimen**")
    uploaded = st.file_uploader(
        "Upload audio",
        type=["wav", "mp3", "aac", "flac", "ogg", "m4a"],
        label_visibility="collapsed",
    )
    use_demo = st.button("⌁ load demo tone (A4 + harmonics)")

    st.markdown("---")
    st.markdown("**02 · Window**")
    max_seconds = st.slider("Analysis window (s)", 1.0, 30.0, 8.0, 0.5)

    st.markdown("---")
    st.markdown("**03 · Decomposition**")
    k_components = st.slider("Top-K dominant sinusoids", 2, 32, 10)

    st.markdown("---")
    st.markdown(f"<div style='font-size:0.65rem;color:{SOFT};letter-spacing:0.16em;"
                f"text-transform:uppercase;line-height:1.6;'>"
                f"PHC202 · Programming Exercise 02<br/>"
                f"Fourier Series ↔ Discrete Fourier Transform"
                f"</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Masthead
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="masthead">
      <div class="vol">Vol. II · No. 02</div>
      <div class="title">
        <h1>Oscilloscope <span style="color:{SIGNAL};font-style:italic;">Laboratory</span></h1>
        <div class="deck">A working broadside on the decomposition, scrutiny, and
        re-synthesis of recorded music by the discrete Fourier transform.</div>
      </div>
      <div class="seal">
        <div class="glyph">◐</div>
        x[n] ⇌ X[k]<br/>fs · N · Hz
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Acquire signal
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load_uploaded(file_bytes: bytes, name: str, max_s: float):
    return load_audio(io.BytesIO(file_bytes), max_seconds=max_s)


@st.cache_data(show_spinner=False)
def _make_demo(max_s: float):
    sr = 22050
    t = np.arange(int(max_s * sr)) / sr
    # A4 fundamental + harmonics — recognizable spectrum for the professor.
    y = (0.55 * np.sin(2 * np.pi * 440 * t)
         + 0.30 * np.sin(2 * np.pi * 880 * t + 0.4)
         + 0.20 * np.sin(2 * np.pi * 1320 * t + 1.1)
         + 0.10 * np.sin(2 * np.pi * 2640 * t)
         + 0.04 * np.random.RandomState(0).standard_normal(t.size))
    y = y / np.max(np.abs(y)) * 0.95
    return y.astype(np.float32), sr


y, sr = None, None
source_label = ""
if uploaded is not None:
    try:
        y, sr = _load_uploaded(uploaded.getvalue(), uploaded.name, max_seconds)
        source_label = uploaded.name
    except Exception as e:
        st.error(f"Could not decode `{uploaded.name}` — {e}")
elif use_demo:
    st.session_state["use_demo"] = True

if y is None and st.session_state.get("use_demo"):
    y, sr = _make_demo(max_seconds)
    source_label = "synthetic A4 + harmonics"

if y is None:
    st.markdown(
        f"""
        <div class="lede">
          Begin by depositing a <em>.wav</em>, <em>.mp3</em>, <em>.aac</em>, <em>.flac</em>,
          or <em>.ogg</em> recording into the sidebar — or summon the demonstration tone.
          The laboratory will then unfold its full apparatus: spectral decomposition,
          dominant-component synthesis, surgical removal of frequency bands, and a
          reconstruction-error audit faithful to the synthesis equation of the
          discrete Fourier transform.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.stop()


# ---------------------------------------------------------------------------
# Section I — The recording
# ---------------------------------------------------------------------------
section("01", "The Specimen", f"source · {source_label}   sr · {sr} Hz   N · {len(y)}")

c1, c2 = st.columns([3, 2])
with c1:
    st.pyplot(plot_waveform(y, sr, "x[n]  —  time-domain recording"), clear_figure=True)
with c2:
    st.markdown('<div class="panel" data-label="Playback">', unsafe_allow_html=True)
    st.audio(to_wav_bytes(y, sr), format="audio/wav")
    duration = len(y) / sr
    st.markdown(
        f"<div style='font-size:0.78rem;color:{SOFT};margin-top:0.6rem;line-height:1.7;'>"
        f"<b>Duration</b> &nbsp;{duration:.3f} s<br/>"
        f"<b>Samples</b> &nbsp;{len(y):,}<br/>"
        f"<b>Nyquist</b> &nbsp;{sr/2:.0f} Hz<br/>"
        f"<b>Bin width</b> &nbsp;{sr/len(y):.3f} Hz"
        f"</div></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Section II — Decomposition (Forward DFT)
# ---------------------------------------------------------------------------
freqs, spectrum = compute_fft(y, sr)
mag = np.abs(spectrum)
components = top_k_components(spectrum, freqs, k=k_components)

section("02", "Decomposition", "X[k] = Σ x[n] · exp(−j 2π k n / N)")

st.pyplot(plot_spectrum(freqs, mag, "|X[f]|  —  magnitude spectrum (peaks marked)",
                        highlights=components), clear_figure=True)

with st.expander("Top-K dominant sinusoids — table"):
    df = pd.DataFrame([
        {"#": i + 1,
         "frequency (Hz)": round(c.freq_hz, 3),
         "amplitude": round(c.amplitude, 6),
         "phase (rad)": round(c.phase_rad, 3),
         "bin k": c.bin_index}
        for i, c in enumerate(components)
    ])
    st.dataframe(df, hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------------
# Section III — Components as waveforms (Fourier series synthesis preview)
# ---------------------------------------------------------------------------
section("03", "Components as Waveforms",
        "each bin → a real sinusoid · 20 ms window")

st.pyplot(plot_components(components, sr, dur=0.02), clear_figure=True)


# ---------------------------------------------------------------------------
# Section IV — Reconstruction & error
# ---------------------------------------------------------------------------
section("04", "Reconstruction Audit", "y[n] = IDFT(X[k])")

y_rec_full = reconstruct(spectrum, n=len(y))
err_full = reconstruction_error(y, y_rec_full)

# Top-K only reconstruction (Fourier-series-style synthesis)
mask_topk = np.zeros_like(spectrum)
for c in components:
    mask_topk[c.bin_index] = spectrum[c.bin_index]
y_rec_topk = reconstruct(mask_topk, n=len(y))
err_topk = reconstruction_error(y, y_rec_topk)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Full IDFT · RMSE", f"{err_full.rmse:.2e}")
m2.metric("Full IDFT · SNR",  f"{err_full.snr_db:.1f} dB")
m3.metric(f"Top-{k_components} · RMSE", f"{err_topk.rmse:.4f}")
m4.metric(f"Top-{k_components} · SNR",  f"{err_topk.snr_db:.1f} dB")

c1, c2 = st.columns(2)
with c1:
    st.markdown('<div class="panel" data-label="Full reconstruction">', unsafe_allow_html=True)
    st.audio(to_wav_bytes(y_rec_full, sr), format="audio/wav")
    st.caption("Should be perceptually identical — bit-exact up to floating-point round-off.")
    st.markdown("</div>", unsafe_allow_html=True)
with c2:
    st.markdown(f'<div class="panel" data-label="Top-{k_components} reconstruction">',
                unsafe_allow_html=True)
    st.audio(to_wav_bytes(y_rec_topk, sr), format="audio/wav")
    st.caption("Synthesis from only the dominant components — Fourier-series style.")
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Section V — Surgery: remove or solo bands
# ---------------------------------------------------------------------------
section("05", "Spectral Surgery", "remove or solo any frequency band")

tab_remove, tab_keep, tab_tone = st.tabs(["✕  Remove bands", "◉  Solo bands", "♪  Pure tone"])

with tab_remove:
    st.markdown(f"<div style='color:{SOFT};font-size:0.78rem;margin-bottom:0.6rem;'>"
                f"Specify up to four frequency ranges to subtract from X[k].</div>",
                unsafe_allow_html=True)
    n_ranges = st.number_input("Number of bands", 1, 4, 1, key="rm_n")
    ranges = []
    cols = st.columns(int(n_ranges))
    presets = [(20, 200), (200, 2000), (2000, 8000), (8000, int(sr / 2))]
    for i, col in enumerate(cols):
        with col:
            lo, hi = presets[i] if i < len(presets) else (100, 1000)
            r = st.slider(f"Band #{i+1}  (Hz)",
                          min_value=20, max_value=int(sr / 2),
                          value=(lo, min(hi, int(sr / 2))),
                          key=f"rm_{i}")
            ranges.append(r)
    spec_rm = filter_spectrum(spectrum, freqs, ranges, mode="remove")
    y_rm = reconstruct(spec_rm, n=len(y))
    err_rm = reconstruction_error(y, y_rm)

    st.pyplot(plot_spectrum(freqs, np.abs(spec_rm),
                            "|X[f]|  after removal", highlights=None), clear_figure=True)
    a, b, c = st.columns([2, 2, 3])
    a.metric("Δ RMSE vs original", f"{err_rm.rmse:.4f}")
    b.metric("Δ SNR", f"{err_rm.snr_db:.1f} dB")
    with c:
        st.markdown('<div class="panel" data-label="Filtered audio">', unsafe_allow_html=True)
        st.audio(to_wav_bytes(y_rm, sr), format="audio/wav")
        st.download_button("Download filtered .wav",
                           data=to_wav_bytes(y_rm, sr),
                           file_name="filtered.wav", mime="audio/wav")
        st.markdown("</div>", unsafe_allow_html=True)

with tab_keep:
    st.markdown(f"<div style='color:{SOFT};font-size:0.78rem;margin-bottom:0.6rem;'>"
                f"Keep only the selected band — the rest of the spectrum is silenced.</div>",
                unsafe_allow_html=True)
    keep_range = st.slider("Pass-band (Hz)", 20, int(sr / 2),
                           (200, 2000), key="keep_band")
    spec_keep = filter_spectrum(spectrum, freqs, [keep_range], mode="keep")
    y_keep = reconstruct(spec_keep, n=len(y))

    st.pyplot(plot_spectrum(freqs, np.abs(spec_keep),
                            f"|X[f]|  passing {keep_range[0]}–{keep_range[1]} Hz"),
              clear_figure=True)
    st.markdown('<div class="panel" data-label="Solo band">', unsafe_allow_html=True)
    st.audio(to_wav_bytes(y_keep, sr), format="audio/wav")
    st.markdown("</div>", unsafe_allow_html=True)

with tab_tone:
    st.markdown(f"<div style='color:{SOFT};font-size:0.78rem;margin-bottom:0.6rem;'>"
                f"Synthesize and audition any pure sinusoid.</div>",
                unsafe_allow_html=True)
    a, b, c = st.columns(3)
    f_tone = a.number_input("Frequency (Hz)", 20.0, float(sr / 2), 440.0, 1.0)
    d_tone = b.slider("Duration (s)", 0.2, 5.0, 1.5, 0.1)
    amp_tone = c.slider("Amplitude", 0.05, 1.0, 0.3, 0.05)
    tone = synth_tone(f_tone, d_tone, sr, amp=amp_tone)
    st.pyplot(plot_waveform(tone[: int(0.01 * sr)], sr,
                            f"pure sinusoid · {f_tone:.1f} Hz · 10 ms preview",
                            color=SIGNAL), clear_figure=True)
    st.markdown('<div class="panel" data-label="Tone">', unsafe_allow_html=True)
    st.audio(to_wav_bytes(tone, sr), format="audio/wav")
    st.markdown("</div>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Colophon
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="colophon">
      <span>Set in Fraunces &amp; JetBrains Mono</span>
      <span>NumPy · SciPy · librosa · Streamlit</span>
      <span>PHC202 · Programming Exercise 02</span>
    </div>
    """,
    unsafe_allow_html=True,
)
