"""Speech audio dataset loader (RAVDESS/TESS/EMO-DB) and synthetic speech generator."""

from __future__ import annotations

from pathlib import Path
import numpy as np


EMOTIONS = ("neutral", "happy", "sad", "angry", "fearful")
SAMPLE_RATE = 16000
DURATION_SEC = 2.5

# Emotion-specific acoustic profiles: (f0_hz, f0_mod_hz, energy,speaking_rate_hz)
_EMOTION_PROFILES: dict[str, tuple[float, float, float, float]] = {
    "neutral": (145.0, 8.0, 0.45, 3.0),
    "happy": (210.0, 28.0, 0.72, 5.2),
    "sad": (118.0, 5.0, 0.30, 1.8),
    "angry": (235.0, 35.0, 0.88, 6.0),
    "fearful": (255.0, 42.0, 0.60, 5.5),
}


def synthesize_emotion_audio(
    emotion: str,
    rng: np.random.Generator,
    sample_rate: int = SAMPLE_RATE,
    duration_sec: float = DURATION_SEC,
) -> np.ndarray:
    """Synthesize a realistic speech-like harmonic waveform for a given emotion."""
    if emotion not in _EMOTION_PROFILES:
        raise ValueError(f"Unsupported emotion '{emotion}'. Expected one of {EMOTIONS}.")

    f0_base, f0_mod, energy, rate = _EMOTION_PROFILES[emotion]
    n_samples = int(sample_rate * duration_sec)
    t = np.linspace(0.0, duration_sec, n_samples, endpoint=False)

    f0 = f0_base + rng.normal(0.0, 10.0) + f0_mod * np.sin(2.0 * np.pi * rate * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sample_rate

    # Fundamental + formants (F1, F2, F3)
    signal = (
        0.55 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase + 0.4)
        + 0.12 * np.sin(3.0 * phase + 0.9)
        + 0.08 * np.sin(4.0 * phase + 1.3)
    )

    # Syllable-like amplitude envelope
    envelope = 0.5 + 0.5 * np.sin(2.0 * np.pi * rate * t + rng.uniform(0, np.pi))
    noise = rng.normal(0.0, 0.03, size=n_samples)
    waveform = energy * signal * envelope + noise
    max_amp = np.max(np.abs(waveform))
    if max_amp > 0:
        waveform = waveform / max_amp * 0.95
    return waveform.astype(np.float32)


def generate_synthetic_speech_dataset(
    samples_per_emotion: int = 120,
    random_state: int = 42,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Generate a balanced synthetic speech dataset across all 5 emotions."""
    rng = np.random.default_rng(random_state)
    waveforms: list[np.ndarray] = []
    labels: list[int] = []

    for label_idx, emotion in enumerate(EMOTIONS):
        for _ in range(samples_per_emotion):
            waveforms.append(synthesize_emotion_audio(emotion, rng))
            labels.append(label_idx)

    return waveforms, np.asarray(labels, dtype=np.int64)


def load_ravdess_directory(data_dir: Path | str) -> tuple[list[np.ndarray], np.ndarray]:
    """Load .wav files from a RAVDESS-formatted directory if available.

    RAVDESS filename format: XX-XX-EMOTION-XX-XX-XX-XX.wav
    Emotion codes: 01=neutral, 03=happy, 04=sad, 05=angry, 06=fearful.
    """
    ravdess_map = {"01": 0, "03": 1, "04": 2, "05": 3, "06": 4}
    import librosa

    waveforms: list[np.ndarray] = []
    labels: list[int] = []
    for wav_path in sorted(Path(data_dir).rglob("*.wav")):
        parts = wav_path.stem.split("-")
        if len(parts) < 3 or parts[2] not in ravdess_map:
            continue
        y, _ = librosa.load(wav_path, sr=SAMPLE_RATE, duration=DURATION_SEC)
        target_len = int(SAMPLE_RATE * DURATION_SEC)
        if len(y) < target_len:
            y = np.pad(y, (0, target_len - len(y)))
        waveforms.append(y[:target_len].astype(np.float32))
        labels.append(ravdess_map[parts[2]])

    if not waveforms:
        raise FileNotFoundError(f"No matching RAVDESS .wav files found in {data_dir}")
    return waveforms, np.asarray(labels, dtype=np.int64)
