"""
utils_ser.py
============
Utility functions for the Speech Emotion Recognition project.
Plotting, seeding, early stopping, audio I/O helpers.
"""

import os
import numpy as np
import random
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def set_seed(seed: int = 42):
    """Set random seed for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyStopping:
    """Early stopping to halt training when validation loss stops improving."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
            return False

        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1

        return self.counter >= self.patience


def plot_confusion_matrix(cm: np.ndarray, labels: list, save_path: str):
    """Plot and save a confusion matrix heatmap."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))

    # Normalize
    cm_norm = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-10)

    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Blues")
    ax.set_title("Confusion Matrix (Normalized)", fontsize=14, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(labels, fontsize=9)

    # Annotate cells with raw count and percentage
    thresh = cm_norm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm_norm[i, j] > thresh else "black"
            ax.text(
                j, i,
                f"{cm[i, j]}\n({cm_norm[i, j]:.1%})",
                ha="center", va="center", color=color, fontsize=8,
            )

    ax.set_ylabel("True Label", fontsize=12)
    ax.set_xlabel("Predicted Label", fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Confusion matrix saved: {save_path}")


def plot_training_history(history: dict, save_path: str):
    """Plot training/validation loss and accuracy curves."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    ax1.plot(epochs, history["train_loss"], "b-", label="Train Loss", linewidth=1.5)
    ax1.plot(epochs, history["val_loss"], "r-", label="Val Loss", linewidth=1.5)
    ax1.set_title("Loss", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epochs, history["train_acc"], "b-", label="Train Acc", linewidth=1.5)
    ax2.plot(epochs, history["val_acc"], "r-", label="Val Acc", linewidth=1.5)
    ax2.set_title("Accuracy", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Training history saved: {save_path}")


def plot_class_distribution(counts: np.ndarray, labels: list, save_path: str):
    """Plot class distribution bar chart."""
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.Set3(np.linspace(0, 1, len(labels)))
    bars = ax.bar(labels, counts, color=colors, edgecolor="gray", linewidth=0.5)

    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
            str(int(count)), ha="center", va="bottom", fontsize=9,
        )

    ax.set_title("Class Distribution", fontsize=13, fontweight="bold")
    ax.set_xlabel("Emotion")
    ax.set_ylabel("Count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"   ✅ Class distribution saved: {save_path}")


def plot_waveform_and_spectrogram(y: np.ndarray, sr: int, title: str, save_path: str):
    """Plot waveform and mel-spectrogram side by side."""
    try:
        import librosa
        import librosa.display
    except ImportError:
        return

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6))

    # Waveform
    librosa.display.waveshow(y, sr=sr, ax=ax1, color="steelblue")
    ax1.set_title(f"Waveform — {title}", fontsize=12, fontweight="bold")
    ax1.set_xlabel("")

    # Mel-spectrogram
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax2, cmap="magma")
    fig.colorbar(img, ax=ax2, format="%+2.0f dB")
    ax2.set_title("Mel Spectrogram", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
