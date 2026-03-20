# 🎤 Speech Emotion Recognition

**Audio → MFCC maps → CNN/RNN classifier.** Real-time prediction via mic or `.wav` with confidence scores per emotion class. Deployed on Hugging Face Spaces.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red?logo=pytorch)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 🚀 Features

### 🏗️ Model Architecture
- **Hybrid CNN-RNN**: CNN extracts local spectral patterns → BiLSTM captures temporal dynamics
- **Attention pooling**: Learns which time-steps matter most for emotion classification
- **3 architectures**: Pure CNN, Pure RNN, or Hybrid CNN-RNN (configurable)

### 🎵 Audio Feature Extraction (Librosa)
- **MFCC** (40 coefficients) + Delta-MFCC
- **Mel-Spectrogram** (128 bands, downsampled)
- **Chroma** (12 pitch classes)
- **Spectral Contrast** (7 bands)
- **Tonnetz** (6 harmonic features)
- **Zero-Crossing Rate** + **RMS Energy**

### 📈 Data Augmentation
- Gaussian noise injection
- Pitch shifting (±2 semitones)
- Time stretching (0.8x–1.2x)
- Speed change with resampling

### 🎯 Real-Time Prediction
- Record via microphone or upload `.wav` / `.mp3` / `.ogg`
- Per-class confidence scores with visual bars
- Waveform + mel-spectrogram visualization
- Emoji-coded emotion display

### 🔍 Error Analysis
- Per-class precision/recall breakdown
- Confusion matrix with normalized percentages
- "Most confused with" analysis for each emotion
- Training history (loss + accuracy curves)

### 📊 Supported Datasets
- **RAVDESS** (Ryerson Audio-Visual Database)
- **TESS** (Toronto Emotional Speech Set)
- **SAVEE** (Surrey Audio-Visual Expressed Emotion)
- **Custom** (your own `emotion_name/` folder structure)

---

## 📦 Installation

```bash
git clone https://github.com/yourusername/speech-emotion-recognition.git
cd speech-emotion-recognition
pip install -r requirements.txt
```

## 🏋️ Training

### With a real dataset

Place your dataset in `data/`:
```
data/
├── ravdess/          # RAVDESS .wav files
│   ├── Actor_01/
│   └── ...
├── tess/             # TESS folders
│   ├── OAF_happy/
│   └── ...
└── custom/           # Or your own
    ├── happy/
    ├── sad/
    └── ...
```

Then run:
```bash
python train.py
```

### Without a dataset (demo mode)

The training script auto-generates synthetic data if no dataset is found:
```bash
python train.py
```

Outputs are saved to `outputs/` (plots, reports) and `models/` (checkpoint).

## ▶️ Inference (Gradio App)

```bash
python app.py
```

Open `http://localhost:7860` in your browser.

### Hugging Face Spaces

1. Create a new Space (SDK: Gradio)
2. Upload all project files + `models/emotion_model.pth`
3. Auto-deploys with live microphone and upload support

---

## 🏗️ Architecture

```
speech-emotion-recognition/
├── app.py                    # Gradio web interface
├── train.py                  # Training pipeline
├── model.py                  # CNN / RNN / CNN-RNN architectures
├── feature_extraction.py     # Librosa feature extraction + augmentation
├── dataset_loader.py         # RAVDESS / TESS / SAVEE / custom loaders
├── utils_ser.py              # Plotting, seeding, early stopping
├── requirements.txt
├── README.md
├── models/
│   └── emotion_model.pth     # Trained checkpoint
├── outputs/
│   ├── confusion_matrix.png
│   ├── training_history.png
│   ├── class_distribution.png
│   └── training_report.json
└── examples/                 # Optional example .wav files
```

## 🎯 Emotion Classes

| Emotion | Emoji | Description |
|---------|-------|-------------|
| Neutral | 😐 | Flat, unemotional speech |
| Calm | 😌 | Relaxed, peaceful tone |
| Happy | 😄 | Joyful, energetic speech |
| Sad | 😢 | Low energy, downcast tone |
| Angry | 😠 | High energy, aggressive |
| Fearful | 😨 | Tense, anxious speech |
| Disgust | 🤢 | Repulsed, contemptuous |
| Surprised | 😲 | Sudden, elevated pitch |

---

## 📋 Training Configuration

All settings are in `train.py` → `DEFAULT_CONFIG`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model_type` | `cnn_rnn` | `cnn`, `rnn`, or `cnn_rnn` |
| `n_mfcc` | 40 | Number of MFCC coefficients |
| `n_mels` | 128 | Mel-spectrogram bands |
| `max_len` | 200 | Time-steps (frames) |
| `batch_size` | 32 | Training batch size |
| `epochs` | 100 | Max training epochs |
| `patience` | 15 | Early stopping patience |
| `augment` | True | Enable data augmentation |
| `dropout` | 0.3 | Dropout rate |
| `hidden_size` | 128 | LSTM hidden dimension |

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
