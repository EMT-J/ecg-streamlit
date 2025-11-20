import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

LEADS = [
    "I",
    "II",
    "III",
    "aVR",
    "aVL",
    "aVF",
    "V1",
    "V2",
    "V3",
    "V4",
    "V5",
    "V6",
]

LEAD_SCALE = {
    "I": 1.0,
    "II": 1.1,
    "III": 0.95,
    "aVR": 0.8,
    "aVL": 0.9,
    "aVF": 1.0,
    "V1": 0.9,
    "V2": 1.05,
    "V3": 1.15,
    "V4": 1.2,
    "V5": 1.1,
    "V6": 1.0,
}


def make_time_axis(duration: float, fs: int = 500) -> np.ndarray:
    return np.linspace(0, duration, int(duration * fs))


def add_gaussian(signal: np.ndarray, t: np.ndarray, center: float, width: float, amplitude: float) -> None:
    signal += amplitude * np.exp(-((t - center) ** 2) / (2 * (width**2)))


def sinus_template(
    t: np.ndarray,
    beat_time: float,
    rr: float,
    scale: float,
    width_factor: float = 1.0,
    include_p: bool = True,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    waveform = np.zeros_like(t)
    rng = rng or np.random.default_rng()

    if include_p:
        add_gaussian(waveform, t, beat_time - 0.25 * rr, 0.018, 0.08 * scale)

    add_gaussian(waveform, t, beat_time - 0.05 * rr, 0.01 * width_factor, -0.12 * scale)
    add_gaussian(waveform, t, beat_time, 0.012 * width_factor, 1.1 * scale)
    add_gaussian(waveform, t, beat_time + 0.05 * rr, 0.018 * width_factor, -0.28 * scale)
    add_gaussian(waveform, t, beat_time + 0.32 * rr, 0.045, 0.34 * scale)

    baseline = 0.02 * np.sin(2 * np.pi * 0.5 * t + rng.uniform(0, np.pi))
    noise = rng.normal(0, 0.01, size=t.shape)
    return waveform + baseline + noise


def irregular_rr_times(duration: float, base_rr: float, variability: float, rng: np.random.Generator) -> list[float]:
    beat_times: list[float] = []
    current = base_rr

    while current < duration + base_rr:
        jitter = rng.normal(0, variability)
        rr = max(0.35, base_rr + jitter)
        beat_times.append(current)
        current += rr

    return beat_times


def afib_rhythm(t: np.ndarray, bpm: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    base_rr = 60 / bpm
    beat_times = irregular_rr_times(t[-1], base_rr, variability=0.18 * base_rr, rng=rng)

    signal = np.zeros_like(t)
    for beat in beat_times:
        signal += sinus_template(t, beat, base_rr, scale, width_factor=1.2, include_p=False, rng=rng)

    fibrillation = 0.05 * np.sin(2 * np.pi * 7 * t + rng.uniform(0, np.pi))
    noise = rng.normal(0, 0.03, size=t.shape)
    return signal + fibrillation + noise


def ventricular_tachycardia(t: np.ndarray, bpm: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    rr = 60 / bpm
    beat_times = np.arange(rr, t[-1] + rr, rr)

    signal = np.zeros_like(t)
    for beat in beat_times:
        signal += sinus_template(t, beat, rr, scale * 0.9, width_factor=2.2, include_p=False, rng=rng)

    noise = rng.normal(0, 0.02, size=t.shape)
    return signal + noise


def ventricular_fibrillation(t: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    low_freq = 0.35 * np.sin(2 * np.pi * 3 * t + rng.uniform(0, np.pi))
    high_freq = 0.18 * np.sin(2 * np.pi * 11 * t + rng.uniform(0, np.pi))
    noise = rng.normal(0, 0.08, size=t.shape)
    return low_freq + high_freq + noise


def sinus_rhythm(t: np.ndarray, bpm: int, scale: float, rng: np.random.Generator) -> np.ndarray:
    rr = 60 / bpm
    beat_times = np.arange(rr, t[-1] + rr, rr)

    signal = np.zeros_like(t)
    for beat in beat_times:
        signal += sinus_template(t, beat, rr, scale, rng=rng)

    return signal


def generate_lead_signal(lead: str, rhythm: str, bpm: int, duration: float, fs: int, seed_offset: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(2024 + seed_offset)
    t = make_time_axis(duration, fs)
    scale = LEAD_SCALE.get(lead, 1.0)

    if rhythm == "정상 동리듬":
        signal = sinus_rhythm(t, bpm, scale, rng)
    elif rhythm == "심방세동":
        signal = afib_rhythm(t, bpm, scale, rng)
    elif rhythm == "심실빈맥":
        vt_bpm = max(bpm, 120)
        signal = ventricular_tachycardia(t, vt_bpm, scale, rng)
    elif rhythm == "심실세동":
        signal = ventricular_fibrillation(t, rng) * scale
    else:
        signal = sinus_rhythm(t, bpm, scale, rng)

    return t, signal


def style_axis(ax: plt.Axes, duration: float) -> None:
    ax.set_facecolor("#fff8f2")
    ax.set_xlim(0, duration)
    ax.set_ylim(-1.5, 1.5)
    major_step = 0.2
    minor_step = 0.04
    ax.set_xticks(np.arange(0, duration + major_step, major_step))
    ax.set_xticks(np.arange(0, duration + minor_step, minor_step), minor=True)
    ax.set_yticks(np.arange(-1.5, 1.6, 0.5))
    ax.set_yticks(np.arange(-1.5, 1.6, 0.1), minor=True)
    ax.grid(which="major", color="#f7cccc", linewidth=0.8)
    ax.grid(which="minor", color="#f7e0e0", linewidth=0.5, alpha=0.8)
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)


def render_12_lead_plot(rhythm: str, bpm: int, duration: float, fs: int = 500) -> plt.Figure:
    fig, axes = plt.subplots(4, 3, figsize=(14, 10), sharex=True, sharey=True)
    axes_flat = axes.flatten()

    for idx, lead in enumerate(LEADS):
        t, signal = generate_lead_signal(lead, rhythm, bpm, duration, fs, seed_offset=idx)
        ax = axes_flat[idx]
        style_axis(ax, duration)
        ax.plot(t, signal, color="black", linewidth=1)
        ax.text(0.02, 0.82, lead, transform=ax.transAxes, fontsize=11, fontweight="bold", color="#0f3057")

    fig.suptitle("12유도 심전도 리듬", fontsize=18, y=0.94)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    return fig


st.title("12유도 심전도 리듬 뷰어")
st.caption("선택한 리듬을 12유도로 간단하게 시각화합니다.")

rhythm = st.selectbox(
    "리듬 선택",
    ["정상 동리듬", "심방세동", "심실빈맥", "심실세동"],
    index=0,
)

default_bpm = 75 if rhythm == "정상 동리듬" else 90
bpm = st.slider("기준 심박수 (bpm)", min_value=40, max_value=180, value=default_bpm, step=5)
duration = st.slider("표시 시간 (초)", min_value=4, max_value=10, value=6, step=1)

fig = render_12_lead_plot(rhythm, bpm, duration)
st.pyplot(fig)
