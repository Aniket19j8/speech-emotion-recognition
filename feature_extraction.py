"""
feature_extraction.py
=====================
Audio feature extraction using Librosa.
MFCC, mel-spectrogram, chroma, spectral contrast, and tonnetz.
Includes data augmentation (noise, pitch, speed, time-stretch).
"""

import numpy as np

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False


def extract_features_from_file(
    file_path: str,
    n_mfcc: int = 40,
    n_mels: int = 128,
    max_len: int = 200,
    sample_rate: int = 22050,
    augment: bool = False,
) -> np.ndarray:
    """
    Extract combined feature matrix from an audio file.
    Returns shape (n_features, max_len) where n_features = n_mfcc + n_mels//4 + extras.
    """
    if not HAS_LIBROSA:
        return _synthetic_features(n_mfcc, n_mels, max_len)

    try:
        y, sr = librosa.load(file_path, sr=sample_rate, duration=5.0)
    except Exception:
        return _synthetic_features(n_mfcc, n_mels, max_len)

    if len(y) < sr * 0.3:
        # Pad very short audio
        y = np.pad(y, (0, int(sr * 0.5) - len(y)), mode="constant")

    features = _extract_features_from_signal(y, sr, n_mfcc, n_mels, max_len)

    if augment:
        aug_features = []
        for aug_fn in [_add_noise, _pitch_shift, _time_stretch, _speed_change]:
            try:
                y_aug = aug_fn(y, sr)
                aug_feat = _extract_features_from_signal(y_aug, sr, n_mfcc, n_mels, max_len)
                aug_features.append(aug_feat)
            except Exception:
                pass
        return features, aug_features

    return features


def extract_features_from_signal(
    y: np.ndarray,
    sr: int,
    n_mfcc: int = 40,
    n_mels: int = 128,
    max_len: int = 200,
) -> np.ndarray:
    """Extract features from a raw audio signal array."""
    return _extract_features_from_signal(y, sr, n_mfcc, n_mels, max_len)


def _extract_features_from_signal(
    y: np.ndarray,
    sr: int,
    n_mfcc: int,
    n_mels: int,
    max_len: int,
) -> np.ndarray:
    """Core feature extraction from a signal."""
    if not HAS_LIBROSA:
        return _synthetic_features(n_mfcc, n_mels, max_len)

    all_features = []

    # 1. MFCCs (n_mfcc coefficients)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    all_features.append(mfcc)

    # 2. Delta MFCCs
    mfcc_delta = librosa.feature.delta(mfcc)
    all_features.append(mfcc_delta)

    # 3. Mel spectrogram (downsampled)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    # Downsample mel to n_mels//4 to keep feature count manageable
    step = max(1, n_mels // (n_mels // 4))
    mel_down = mel_spec_db[::step, :]
    all_features.append(mel_down)

    # 4. Chroma (12 features)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    all_features.append(chroma)

    # 5. Spectral contrast (7 features)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    all_features.append(contrast)

    # 6. Tonnetz (6 features)
    try:
        harmonic = librosa.effects.harmonic(y)
        tonnetz = librosa.feature.tonnetz(y=harmonic, sr=sr)
        all_features.append(tonnetz)
    except Exception:
        pass

    # 7. Zero crossing rate (1 feature)
    zcr = librosa.feature.zero_crossing_rate(y)
    all_features.append(zcr)

    # 8. RMS energy (1 feature)
    rms = librosa.feature.rms(y=y)
    all_features.append(rms)

    # Concatenate all and pad/truncate to max_len
    combined = np.concatenate(all_features, axis=0)  # (total_features, time_frames)
    combined = _pad_or_truncate(combined, max_len)

    return combined


def extract_features_from_dataset(
    file_paths: list,
    labels: list,
    n_mfcc: int = 40,
    n_mels: int = 128,
    max_len: int = 200,
    sample_rate: int = 22050,
    augment: bool = False,
) -> tuple:
    """Extract features from a list of files. Returns (X, y)."""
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

    return X, y_out


def get_feature_dim(n_mfcc: int = 40, n_mels: int = 128) -> int:
    """Estimate total feature dimension."""
    mfcc_dim = n_mfcc
    delta_dim = n_mfcc
    mel_dim = n_mels // 4
    chroma_dim = 12
    contrast_dim = 7
    tonnetz_dim = 6
    zcr_dim = 1
    rms_dim = 1
    return mfcc_dim + delta_dim + mel_dim + chroma_dim + contrast_dim + tonnetz_dim + zcr_dim + rms_dim


def _pad_or_truncate(features: np.ndarray, max_len: int) -> np.ndarray:
    """Pad or truncate the time dimension to max_len."""
    n_features, n_time = features.shape
    if n_time >= max_len:
        return features[:, :max_len]
    else:
        pad_width = max_len - n_time
        return np.pad(features, ((0, 0), (0, pad_width)), mode="constant")


def _synthetic_features(n_mfcc: int, n_mels: int, max_len: int) -> np.ndarray:
    """Return random features when librosa is not available."""
    n_features = get_feature_dim(n_mfcc, n_mels)
    return np.random.randn(n_features, max_len).astype(np.float32)


# ─────────────────────────── AUGMENTATION ───────────────────────────
def _add_noise(y: np.ndarray, sr: int) -> np.ndarray:
    """Add Gaussian noise."""
    noise = np.random.randn(len(y)) * 0.005
    return y + noise


def _pitch_shift(y: np.ndarray, sr: int) -> np.ndarray:
    """Random pitch shift ±2 semitones."""
    n_steps = np.random.uniform(-2, 2)
    return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=n_steps)


def _time_stretch(y: np.ndarray, sr: int) -> np.ndarray:
    """Random time stretch 0.8x–1.2x."""
    rate = np.random.uniform(0.8, 1.2)
    return librosa.effects.time_stretch(y=y, rate=rate)


def _speed_change(y: np.ndarray, sr: int) -> np.ndarray:
    """Change playback speed (resample)."""
    speed = np.random.uniform(0.9, 1.1)
    y_changed = librosa.resample(y, orig_sr=sr, target_sr=int(sr * speed))
    # Trim or pad to original length
    if len(y_changed) > len(y):
        y_changed = y_changed[: len(y)]
    else:
        y_changed = np.pad(y_changed, (0, len(y) - len(y_changed)))
    return y_changed
