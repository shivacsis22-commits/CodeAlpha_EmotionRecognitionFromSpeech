"""Train and evaluate CNN & BiLSTM models for Speech Emotion Recognition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.data_loader import EMOTIONS, generate_synthetic_speech_dataset, load_ravdess_directory
from src.features import extract_mfcc_batch
from src.model import EmotionBiLSTM, EmotionCNN1D


def _train_model(
    model: nn.Module,
    train_loader: DataLoader,
    X_val: torch.Tensor,
    y_val: np.ndarray,
    epochs: int = 20,
    lr: float = 1e-3,
    device: str = "cpu",
) -> tuple[nn.Module, dict[str, list[float]]]:
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history: dict[str, list[float]] = {"loss": [], "val_acc": []}

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val.to(device)).argmax(dim=1).cpu().numpy()
        history["loss"].append(running_loss / len(train_loader.dataset))
        history["val_acc"].append(float(accuracy_score(y_val, val_preds)))

    return model, history


def train_and_evaluate(
    data_dir: Path | None = None,
    reports_dir: Path = Path("reports"),
    models_dir: Path = Path("models"),
    epochs: int = 20,
    samples_per_emotion: int = 120,
    random_state: int = 42,
) -> dict:
    """Run MFCC extraction, train CNN & BiLSTM, evaluate, and export plots."""
    torch.manual_seed(random_state)
    np.random.seed(random_state)

    if data_dir is not None and data_dir.exists():
        waveforms, labels = load_ravdess_directory(data_dir)
    else:
        waveforms, labels = generate_synthetic_speech_dataset(
            samples_per_emotion=samples_per_emotion,
            random_state=random_state,
        )

    X_mfcc = extract_mfcc_batch(waveforms)
    X_train, X_test, y_train, y_test = train_test_split(
        X_mfcc, labels, test_size=0.2, stratify=labels, random_state=random_state
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    X_test_t = torch.tensor(X_test)

    candidates = {
        "CNN-1D": EmotionCNN1D(n_mfcc=X_mfcc.shape[1], num_classes=len(EMOTIONS)),
        "BiLSTM": EmotionBiLSTM(n_mfcc=X_mfcc.shape[1], num_classes=len(EMOTIONS)),
    }

    results = []
    best_name, best_acc, best_model, best_cm = "", -1.0, None, None
    histories = {}

    for name, net in candidates.items():
        trained, hist = _train_model(net, train_loader, X_test_t, y_test, epochs=epochs, device=device)
        histories[name] = hist
        trained.eval()
        with torch.no_grad():
            preds = trained(X_test_t.to(device)).argmax(dim=1).cpu().numpy()

        acc = float(accuracy_score(y_test, preds))
        f1 = float(f1_score(y_test, preds, average="macro"))
        cm = confusion_matrix(y_test, preds)
        results.append({"model": name, "accuracy": round(acc, 4), "macro_f1": round(f1, 4)})
        print(f"\n=== {name} ===\n{classification_report(y_test, preds, target_names=EMOTIONS, digits=4)}")

        if acc > best_acc:
            best_acc, best_name, best_model, best_cm = acc, name, trained, cm

    models_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_model.state_dict(), models_dir / "best_emotion_model.pt")

    figures_dir = reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues", xticklabels=EMOTIONS, yticklabels=EMOTIONS)
    plt.title(f"Confusion Matrix — {best_name} (Acc={best_acc:.2%})")
    plt.xlabel("Predicted Emotion")
    plt.ylabel("Actual Emotion")
    plt.tight_layout()
    plt.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 4.5))
    for name, hist in histories.items():
        plt.plot(hist["val_acc"], label=f"{name} Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Training Progress — Speech Emotion Recognition")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figures_dir / "training_curves.png", dpi=150)
    plt.close()

    summary = {"best_model": best_name, "results": results}
    (reports_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train_and_evaluate(data_dir=args.data_dir, epochs=args.epochs)
