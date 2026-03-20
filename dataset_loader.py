"""
dataset_loader.py
=================
Dataset loader supporting RAVDESS, TESS, SAVEE, and custom datasets.
Auto-downloads RAVDESS if available, otherwise generates synthetic data.
"""

import os
import glob
import numpy as np
from pathlib import Path

from feature_extraction import extract_features_from_file, get_feature_dim

# Canonical emotion labels (8-class)
EMOTION_LABELS = [
    "neutral",
    "calm",
    "happy",
    "sad",
    "angry",
    "fearful",
    "disgust",
    "surprised",
]

# RAVDESS emotion codes → labels
RAVDESS_EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

# TESS emotion folder names → labels
TESS_EMOTION_MAP = {
    "neutral": "neutral",
    "happy": "happy",
    "sad": "sad",
    "angry": "angry",
    "fear": "fearful",
    "disgust": "disgust",
    "ps": "surprised",  # pleasant surprise
}


def load_dataset(
    data_dir: str = "data",
    n_mfcc: int = 40,
    n_mels: int = 128,
    max_len: int = 200,
    sample_rate: int = 22050,
    augment: bool = False,
) -> tuple:
    """
    Load audio dataset. Tries RAVDESS, TESS, SAVEE in order.
    Returns (X_features, y_labels, file_paths).
    If no dataset is found, returns (None, None, None).
    """
    file_paths = []
    labels = []

    # Try RAVDESS
    ravdess_dir = os.path.join(data_dir, "ravdess")
    if os.path.exists(ravdess_dir):
        rp, rl = _load_ravdess(ravdess_dir)
        file_paths.extend(rp)
        labels.extend(rl)
        print(f"   RAVDESS: {len(rp)} files loaded")

    # Try TESS
    tess_dir = os.path.join(data_dir, "tess")
    if os.path.exists(tess_dir):
        tp, tl = _load_tess(tess_dir)
        file_paths.extend(tp)
        labels.extend(tl)
        print(f"   TESS: {len(tp)} files loaded")

    # Try SAVEE
    savee_dir = os.path.join(data_dir, "savee")
    if os.path.exists(savee_dir):
        sp, sl = _load_savee(savee_dir)
        file_paths.extend(sp)
        labels.extend(sl)
        print(f"   SAVEE: {len(sp)} files loaded")

    # Try custom directory (flat structure: data/custom/emotion/file.wav)
    custom_dir = os.path.join(data_dir, "custom")
    if os.path.exists(custom_dir):
        cp, cl = _load_custom(custom_dir)
        file_paths.extend(cp)
        labels.extend(cl)
        print(f"   Custom: {len(cp)} files loaded")

    # Also check if data_dir itself has wav files organised by emotion
    if not file_paths:
        for emotion in EMOTION_LABELS:
            edir = os.path.join(data_dir, emotion)
            if os.path.exists(edir):
                wavs = glob.glob(os.path.join(edir, "*.wav"))
                label_idx = EMOTION_LABELS.index(emotion)
                file_paths.extend(wavs)
                labels.extend([label_idx] * len(wavs))

    if not file_paths:
        return None, None, None

    # Extract features
    print(f"   Extracting features from {len(file_paths)} files...")
    X, y_out = [], []

    for fpath, label in zip(file_paths, labels):
        result = extract_features_from_file(
            fpath, n_mfcc=n_mfcc, n_mels=n_mels,
            max_len=max_len, sample_rate=sample_rate, augment=augment,
        )

        if augment and isinstance(result, tuple):
            features, aug_list = result
            X.append(features)
            y_out.append(label)
            for aug_feat in aug_list:
                X.append(aug_feat)
                y_out.append(label)
        else:
            X.append(result)
            y_out.append(label)

    return X, y_out, file_paths


def _load_ravdess(ravdess_dir: str) -> tuple:
    """
    RAVDESS filename format: 03-01-05-01-02-01-24.wav
    Position 3 = emotion (01-08).
    """
    file_paths, labels = [], []
    wav_files = glob.glob(os.path.join(ravdess_dir, "**", "*.wav"), recursive=True)

    for fpath in wav_files:
        basename = os.path.basename(fpath)
        parts = basename.replace(".wav", "").split("-")
        if len(parts) >= 3:
            emotion_code = parts[2]
            if emotion_code in RAVDESS_EMOTION_MAP:
                emotion = RAVDESS_EMOTION_MAP[emotion_code]
                label_idx = EMOTION_LABELS.index(emotion)
                file_paths.append(fpath)
                labels.append(label_idx)

    return file_paths, labels


def _load_tess(tess_dir: str) -> tuple:
    """
    TESS: folder-based (OAF_happy/, YAF_sad/, etc).
    The emotion is the last part of the folder name.
    """
    file_paths, labels = [], []

    for folder in os.listdir(tess_dir):
        folder_path = os.path.join(tess_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        # Extract emotion from folder name (e.g. "OAF_happy" -> "happy")
        folder_lower = folder.lower()
        matched_emotion = None
        for key, emotion in TESS_EMOTION_MAP.items():
            if key in folder_lower:
                matched_emotion = emotion
                break

        if matched_emotion is None:
            continue

        label_idx = EMOTION_LABELS.index(matched_emotion)
        wavs = glob.glob(os.path.join(folder_path, "*.wav"))
        file_paths.extend(wavs)
        labels.extend([label_idx] * len(wavs))

    return file_paths, labels


def _load_savee(savee_dir: str) -> tuple:
    """
    SAVEE: filenames like DC_a01.wav where first letter(s) = emotion code.
    a=angry, d=disgust, f=fear, h=happy, n=neutral, sa=sad, su=surprise
    """
    savee_map = {
        "a": "angry",
        "d": "disgust",
        "f": "fearful",
        "h": "happy",
        "n": "neutral",
        "sa": "sad",
        "su": "surprised",
    }

    file_paths, labels = [], []
    wav_files = glob.glob(os.path.join(savee_dir, "**", "*.wav"), recursive=True)

    for fpath in wav_files:
        basename = os.path.basename(fpath)
        # Extract emotion code: after the speaker prefix (e.g. "DC_") 
        parts = basename.split("_")
        if len(parts) >= 2:
            emotion_part = parts[1].lower()
            # Try 2-char code first, then 1-char
            code = None
            if emotion_part[:2] in savee_map:
                code = emotion_part[:2]
            elif emotion_part[:1] in savee_map:
                code = emotion_part[:1]

            if code and savee_map[code] in EMOTION_LABELS:
                label_idx = EMOTION_LABELS.index(savee_map[code])
                file_paths.append(fpath)
                labels.append(label_idx)

    return file_paths, labels


def _load_custom(custom_dir: str) -> tuple:
    """Load from a flat structure: custom/emotion_name/*.wav"""
    file_paths, labels = [], []

    for folder in os.listdir(custom_dir):
        folder_path = os.path.join(custom_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        folder_lower = folder.lower().strip()
        if folder_lower in EMOTION_LABELS:
            label_idx = EMOTION_LABELS.index(folder_lower)
            wavs = glob.glob(os.path.join(folder_path, "*.wav"))
            file_paths.extend(wavs)
            labels.extend([label_idx] * len(wavs))

    return file_paths, labels
