"""Deep learning architectures (1D-CNN and BiLSTM) for Speech Emotion Recognition."""

from __future__ import annotations

import torch
import torch.nn as nn


class EmotionCNN1D(nn.Module):
    """1D Convolutional Neural Network over MFCC sequences."""

    def __init__(self, n_mfcc: int = 40, num_classes: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_mfcc, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.25),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class EmotionBiLSTM(nn.Module):
    """Bidirectional LSTM over MFCC time frames."""

    def __init__(self, n_mfcc: int = 40, hidden_size: int = 64, num_classes: int = 5) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_mfcc,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=0.25,
            bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input x: (B, n_mfcc, T) -> (B, T, n_mfcc)
        seq = x.transpose(1, 2)
        out, _ = self.lstm(seq)
        pooled = out.mean(dim=1)
        return self.classifier(pooled)
