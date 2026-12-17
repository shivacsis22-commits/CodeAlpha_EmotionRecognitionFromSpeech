"""MFCC (Mel-Frequency Cepstral Coefficients) feature extraction for speech audio."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct

from src.data_loader import SAMPLE_RATE


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _scipy_mfcc(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = 40,
    n_fft: int = 512,
    hop_length: int = 256,
    n_mels: int = 40,
) -> np.ndarray:
    """Compute MFCCs using NumPy + SciPy (fallback when librosa is not installed)."""
    pre_emphasis = np.append(waveform[0], waveform[1:] - 0.97 * waveform[:-1])
    num_frames = max(1, 1 + (len(pre_emphasis) - n_fft) // hop_length)
    pad_len = (num_frames - 1) * hop_length + n_fft
    if len(pre_emphasis) < pad_len:
        pre_emphasis = np.pad(pre_emphasis, (0, pad_len - len(pre_emphasis)))

    indices = np.arange(n_fft)[None, :] + np.arange(num_frames)[:, None] * hop_length
    frames = pre_emphasis[indices] * np.hamming(n_fft)
    mag_spec = np.abs(np.fft.rfft(frames, n=n_fft))
    pow_spec = (1.0 / n_fft) * (mag_spec ** 2)

    low_mel = float(_hz_to_mel(0.0))
    high_mel = float(_hz_to_mel(sample_rate / 2.0))
    mel_points = np.linspace(low_mel, high_mel, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bins = np.floor((n_fft + 1) * hz_points / sample_rate).astype(int)

    fbank = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(left, center):
            if center > left:
                fbank[m - 1, k] = (k - left) / (center - left)
        for k in range(center, right):
            if right > center:
                fbank[m - 1, k] = (right - k) / (right - center)

    mel_energy = np.dot(pow_spec, fbank.T)
    mel_energy = np.where(mel_energy == 0, np.finfo(float).eps, mel_energy)
    log_mel = np.log(mel_energy)
    mfcc = dct(log_mel, type=2, axis=1, norm="ortho")[:, :n_mfcc]
    return mfcc.T.astype(np.float32)


def extract_mfcc(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = 40,
    max_frames: int = 128,
) -> np.ndarray:
    """Extract normalized MFCC matrix of shape (n_mfcc, max_frames)."""
    try:
        import librosa

        mfcc = librosa.feature.mfcc(y=waveform, sr=sample_rate, n_mfcc=n_mfcc)
    except ImportError:
        mfcc = _scipy_mfcc(waveform, sample_rate=sample_rate, n_mfcc=n_mfcc)

    # Pad or truncate time axis to fixed length
    if mfcc.shape[1] < max_frames:
        pad_width = max_frames - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode="constant")
    else:
        mfcc = mfcc[:, :max_frames]

    mean = np.mean(mfcc, axis=1, keepdims=True)
    std = np.std(mfcc, axis=1, keepdims=True) + 1e-6
    return ((mfcc - mean) / std).astype(np.float32)


def extract_mfcc_batch(
    waveforms: list[np.ndarray],
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = 40,
    max_frames: int = 128,
) -> np.ndarray:
    """Extract MFCC tensor of shape (N, n_mfcc, max_frames)."""
    return np.stack(
        [extract_mfcc(w, sample_rate=sample_rate, n_mfcc=n_mfcc, max_frames=max_frames) for w in waveforms],
        axis=0,
    )
