"""Unit tests for Speech Emotion Recognition dataset and MFCC extraction."""

from __future__ import annotations

from src.data_loader import EMOTIONS, generate_synthetic_speech_dataset
from src.features import extract_mfcc_batch


def test_synthetic_speech_dataset_shape_and_labels() -> None:
    waveforms, labels = generate_synthetic_speech_dataset(samples_per_emotion=4, random_state=7)
    assert len(waveforms) == len(EMOTIONS) * 4
    assert len(labels) == len(waveforms)
    assert set(labels.tolist()) == set(range(len(EMOTIONS)))


def test_mfcc_extraction_output_shape() -> None:
    waveforms, _ = generate_synthetic_speech_dataset(samples_per_emotion=2, random_state=7)
    mfcc_batch = extract_mfcc_batch(waveforms, n_mfcc=40, max_frames=128)
    assert mfcc_batch.shape == (len(waveforms), 40, 128)
