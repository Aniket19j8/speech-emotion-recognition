"""
train.py
========
Speech Emotion Recognition Training Pipeline
Hybrid CNN-RNN on MFCC + Mel-Spectrogram features via Librosa.
Includes confusion matrix error analysis for robust multi-class debugging.
"""

import os
import json
import numpy as np
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score,
)

from model import EmotionCNNRNN, EmotionCNN, EmotionRNN
from dataset_loader import load_dataset, EMOTION_LABELS
from utils_ser import (
    plot_confusion_matrix,
    plot_training_history,
    plot_class_distribution,
    set_seed,
    EarlyStopping,
)

# ─────────────────────────── CONFIG ───────────────────────────
DEFAULT_CONFIG = {
    "seed": 42,
    "batch_size": 32,
    "epochs": 100,
    "learning_rate": 0.001,
    "weight_decay": 1e-4,
    "patience": 15,
    "model_type": "cnn_rnn",  # "cnn", "rnn", "cnn_rnn"
    "n_mfcc": 40,
    "n_mels": 128,
    "max_len": 200,
    "sample_rate": 22050,
    "augment": True,
    "dropout": 0.3,
    "hidden_size": 128,
    "num_layers": 2,
    "test_split": 0.2,
    "val_split": 0.15,
    "use_class_weights": True,
}


def _generate_synthetic_data(cfg):
    """Generate synthetic MFCC-like features for demo when no real dataset is available."""
    np.random.seed(cfg["seed"])
    n_samples = 1600
    n_classes = len(EMOTION_LABELS)
    n_features = cfg["n_mfcc"] + cfg["n_mels"] // 4
    max_len = cfg["max_len"]

    X, y = [], []

    for cls_idx in range(n_classes):
        for _ in range(n_samples // n_classes):
            base_freq = 0.1 + cls_idx * 0.05
            energy = 0.5 + cls_idx * 0.1
            noise_level = 0.3

            features = np.zeros((n_features, max_len))
            for f in range(n_features):
                t = np.linspace(0, 4 * np.pi, max_len)
                signal = energy * np.sin(base_freq * (f + 1) * t + cls_idx)
                signal += noise_level * np.random.randn(max_len)
                if cls_idx % 2 == 0:
                    signal *= np.exp(-0.001 * f * t)
                else:
                    signal *= np.exp(0.0005 * f * np.sin(t))
                features[f] = signal

            X.append(features)
            y.append(cls_idx)

    return X, y


def train_model(config: dict = None):
    """Full training loop with validation, early stopping, and error analysis."""
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n{'='*60}")
    print(f"  Speech Emotion Recognition — Training Pipeline")
    print(f"  Device: {device} | Model: {cfg['model_type']}")
    print(f"{'='*60}\n")

    # ── Load Data ──
    print("[1/6] Loading dataset...")
    X, y, file_paths = load_dataset(
        n_mfcc=cfg["n_mfcc"],
        n_mels=cfg["n_mels"],
        max_len=cfg["max_len"],
        sample_rate=cfg["sample_rate"],
        augment=cfg["augment"],
    )

    if X is None or len(X) == 0:
        print("⚠️  No dataset found. Generating synthetic data for demo...")
        X, y = _generate_synthetic_data(cfg)
        file_paths = [f"synthetic_{i}.wav" for i in range(len(X))]

    print(f"   Loaded {len(X)} samples, {len(EMOTION_LABELS)} classes")
    print(f"   Feature shape: {np.array(X[0]).shape}")

    # ── Convert to tensors ──
    print("\n[2/6] Preparing data splits...")
    X_np = np.array(X)
    y_np = np.array(y)

    # Shape: (batch, 1, features, time) for CNN input
    if X_np.ndim == 2:
        X_np = X_np[:, np.newaxis, np.newaxis, :]
    elif X_np.ndim == 3:
        X_np = X_np[:, np.newaxis, :, :]

    X_tensor = torch.FloatTensor(X_np)
    y_tensor = torch.LongTensor(y_np)

    n_samples = len(X_tensor)
    n_test = int(n_samples * cfg["test_split"])
    n_val = int(n_samples * cfg["val_split"])
    n_train = n_samples - n_test - n_val

    dataset = TensorDataset(X_tensor, y_tensor)
    train_set, val_set, test_set = random_split(
        dataset, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(cfg["seed"]),
    )

    train_loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False)
    test_loader = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False)

    print(f"   Train: {n_train} | Val: {n_val} | Test: {n_test}")

    # ── Class Distribution ──
    os.makedirs("outputs", exist_ok=True)
    class_counts = np.bincount(y_np, minlength=len(EMOTION_LABELS))
    print(f"   Class distribution: {dict(zip(EMOTION_LABELS, class_counts))}")
    plot_class_distribution(class_counts, EMOTION_LABELS, "outputs/class_distribution.png")

    # ── Class weights ──
    class_weights = None
    if cfg["use_class_weights"]:
        total = class_counts.sum()
        class_weights = torch.FloatTensor(
            [total / (len(EMOTION_LABELS) * (c + 1)) for c in class_counts]
        ).to(device)

    # ── Build Model ──
    print(f"\n[3/6] Building {cfg['model_type']} model...")
    n_features = X_tensor.shape[2]
    n_time = X_tensor.shape[3]
    n_classes = len(EMOTION_LABELS)

    if cfg["model_type"] == "cnn_rnn":
        model = EmotionCNNRNN(
            n_features=n_features, n_time=n_time, n_classes=n_classes,
            hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
        )
    elif cfg["model_type"] == "cnn":
        model = EmotionCNN(
            n_features=n_features, n_time=n_time, n_classes=n_classes,
            dropout=cfg["dropout"],
        )
    else:
        model = EmotionRNN(
            n_features=n_features, n_classes=n_classes,
            hidden_size=cfg["hidden_size"], num_layers=cfg["num_layers"],
            dropout=cfg["dropout"],
        )

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total params: {total_params:,} | Trainable: {trainable_params:,}")

    # ── Loss & Optimizer ──
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    early_stopping = EarlyStopping(patience=cfg["patience"])

    # ── Training Loop ──
    print(f"\n[4/6] Training for up to {cfg['epochs']} epochs...")
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_model_state = None

    for epoch in range(cfg["epochs"]):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for batch_X, batch_y in train_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * batch_X.size(0)
            _, predicted = outputs.max(1)
            train_total += batch_y.size(0)
            train_correct += predicted.eq(batch_y).sum().item()

        train_loss /= train_total
        train_acc = train_correct / train_total

        # ── Validate ──
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
                _, predicted = outputs.max(1)
                val_total += batch_y.size(0)
                val_correct += predicted.eq(batch_y).sum().item()

        val_loss /= max(val_total, 1)
        val_acc = val_correct / max(val_total, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        scheduler.step(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"   Epoch {epoch+1:3d}/{cfg['epochs']} | "
                f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
            )

        if early_stopping(val_loss):
            print(f"   ⚡ Early stopping at epoch {epoch+1}")
            break

    # ── Evaluation ──
    print(f"\n[5/6] Evaluating on test set...")
    if best_model_state:
        model.load_state_dict(best_model_state)
    model = model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_X, batch_y in test_loader:
            batch_X = batch_X.to(device)
            outputs = model(batch_X)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_y.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    test_acc = accuracy_score(all_labels, all_preds)
    test_f1 = f1_score(all_labels, all_preds, average="weighted")
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(n_classes)))
    report = classification_report(all_labels, all_preds, target_names=EMOTION_LABELS, output_dict=True)

    print(f"\n   {'='*40}")
    print(f"   Test Accuracy:      {test_acc:.4f}")
    print(f"   Test F1 (weighted): {test_f1:.4f}")
    print(f"   Best Val Accuracy:  {best_val_acc:.4f}")
    print(f"   {'='*40}")
    print(f"\n{classification_report(all_labels, all_preds, target_names=EMOTION_LABELS)}")

    # ── Error Analysis ──
    _error_analysis(all_labels, all_preds, cm, EMOTION_LABELS)

    # ── Save Artifacts ──
    print(f"\n[6/6] Saving artifacts...")
    os.makedirs("models", exist_ok=True)

    model_path = "models/emotion_model.pth"
    torch.save({
        "model_state_dict": best_model_state or model.state_dict(),
        "config": cfg,
        "emotion_labels": EMOTION_LABELS,
        "n_features": n_features,
        "n_time": n_time,
        "n_classes": n_classes,
        "test_accuracy": test_acc,
        "test_f1": test_f1,
    }, model_path)
    print(f"   ✅ Model saved: {model_path}")

    plot_confusion_matrix(cm, EMOTION_LABELS, "outputs/confusion_matrix.png")
    plot_training_history(history, "outputs/training_history.png")

    report_data = {
        "timestamp": datetime.now().isoformat(),
        "config": cfg,
        "test_accuracy": float(test_acc),
        "test_f1": float(test_f1),
        "best_val_accuracy": float(best_val_acc),
        "classification_report": report,
        "total_params": total_params,
        "epochs_trained": len(history["train_loss"]),
    }
    with open("outputs/training_report.json", "w") as f:
        json.dump(report_data, f, indent=2, default=str)

    print(f"\n{'='*60}")
    print(f"  Training complete! Artifacts in ./outputs/ and ./models/")
    print(f"{'='*60}\n")
    return model, history, report_data


def _error_analysis(labels, preds, cm, emotion_labels):
    """Per-class error analysis for multi-class debugging."""
    print("\n📊 Error Analysis:")
    print("-" * 60)
    n_classes = len(emotion_labels)
    for i in range(n_classes):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        total = cm[i, :].sum()
        if total == 0:
            continue
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)

        confusions = cm[i, :].copy()
        confusions[i] = 0
        if confusions.sum() > 0:
            most_confused_idx = confusions.argmax()
            most_confused = emotion_labels[most_confused_idx]
            confused_pct = confusions[most_confused_idx] / total
        else:
            most_confused = "None"
            confused_pct = 0.0

        print(
            f"   {emotion_labels[i]:12s} | P: {precision:.2f} R: {recall:.2f} | "
            f"Most confused with: {most_confused} ({confused_pct:.1%})"
        )


if __name__ == "__main__":
    train_model()
