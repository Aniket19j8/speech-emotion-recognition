"""
app.py
======
Gradio interface for Speech Emotion Recognition.
Real-time prediction via microphone or .wav file upload
with confidence scores per emotion class.
Deployed on Hugging Face Spaces.
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import tempfile

import gradio as gr

from model import EmotionCNNRNN, EmotionCNN, EmotionRNN
from feature_extraction import extract_features_from_signal, get_feature_dim, _pad_or_truncate
from dataset_loader import EMOTION_LABELS

try:
    import librosa
    HAS_LIBROSA = True
except ImportError:
    HAS_LIBROSA = False

# ─────────────────── GLOBAL STATE ───────────────────
MODEL = None
CONFIG = None
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Emotion display colours / emojis
EMOTION_META = {
    "neutral":   {"emoji": "😐", "color": "#9e9e9e"},
    "calm":      {"emoji": "😌", "color": "#81d4fa"},
    "happy":     {"emoji": "😄", "color": "#fdd835"},
    "sad":       {"emoji": "😢", "color": "#5c6bc0"},
    "angry":     {"emoji": "😠", "color": "#e53935"},
    "fearful":   {"emoji": "😨", "color": "#ab47bc"},
    "disgust":   {"emoji": "🤢", "color": "#66bb6a"},
    "surprised": {"emoji": "😲", "color": "#ff7043"},
}


def load_model(model_path: str = "models/emotion_model.pth"):
    """Load a saved model checkpoint."""
    global MODEL, CONFIG

    if not os.path.exists(model_path):
        print(f"⚠️  Model not found at {model_path}. Using demo mode.")
        return False

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    cfg = checkpoint["config"]
    CONFIG = cfg

    n_features = checkpoint["n_features"]
    n_time = checkpoint["n_time"]
    n_classes = checkpoint["n_classes"]

    model_type = cfg.get("model_type", "cnn_rnn")

    if model_type == "cnn_rnn":
        model = EmotionCNNRNN(
            n_features=n_features, n_time=n_time, n_classes=n_classes,
            hidden_size=cfg.get("hidden_size", 128),
            num_layers=cfg.get("num_layers", 2),
            dropout=cfg.get("dropout", 0.3),
        )
    elif model_type == "cnn":
        model = EmotionCNN(
            n_features=n_features, n_time=n_time, n_classes=n_classes,
            dropout=cfg.get("dropout", 0.3),
        )
    else:
        model = EmotionRNN(
            n_features=n_features, n_classes=n_classes,
            hidden_size=cfg.get("hidden_size", 128),
            num_layers=cfg.get("num_layers", 2),
            dropout=cfg.get("dropout", 0.3),
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    MODEL = model

    acc = checkpoint.get("test_accuracy", "N/A")
    f1 = checkpoint.get("test_f1", "N/A")
    print(f"✅ Model loaded: {model_type} | Test Acc: {acc} | F1: {f1}")
    return True


def predict_emotion(audio_input) -> tuple:
    """
    Predict emotion from audio input.
    audio_input: tuple (sample_rate, numpy_array) from Gradio
    Returns: (label_confidences_dict, result_html, waveform_plot)
    """
    if audio_input is None:
        return {}, "<p style='color:red;'>No audio input received.</p>", None

    sr, y = audio_input

    # Convert to float32 mono
    y = y.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(axis=1)

    # Normalise
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val

    # Resample to expected rate
    target_sr = CONFIG["sample_rate"] if CONFIG else 22050
    if HAS_LIBROSA and sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    # Duration check
    duration = len(y) / sr
    if duration < 0.3:
        return {}, "<p style='color:orange;'>Audio too short. Please record at least 0.5 seconds.</p>", None

    # Trim silence
    if HAS_LIBROSA:
        y, _ = librosa.effects.trim(y, top_db=25)

    # Extract features
    n_mfcc = CONFIG.get("n_mfcc", 40) if CONFIG else 40
    n_mels = CONFIG.get("n_mels", 128) if CONFIG else 128
    max_len = CONFIG.get("max_len", 200) if CONFIG else 200

    features = extract_features_from_signal(y, sr, n_mfcc=n_mfcc, n_mels=n_mels, max_len=max_len)

    # Predict
    if MODEL is not None:
        x_tensor = torch.FloatTensor(features).unsqueeze(0).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits = MODEL(x_tensor)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
    else:
        # Demo mode: generate plausible predictions
        probs = _demo_predict(y, sr)

    # Build output
    label_scores = {
        f"{EMOTION_META.get(lbl, {}).get('emoji', '')} {lbl}": float(probs[i])
        for i, lbl in enumerate(EMOTION_LABELS)
    }

    # Top prediction
    top_idx = np.argmax(probs)
    top_label = EMOTION_LABELS[top_idx]
    top_conf = probs[top_idx]
    meta = EMOTION_META.get(top_label, {"emoji": "❓", "color": "#ccc"})

    result_html = f"""
    <div style="text-align:center; padding:20px; border-radius:12px;
                background: linear-gradient(135deg, {meta['color']}22, {meta['color']}44);
                border: 2px solid {meta['color']};">
        <div style="font-size:64px;">{meta['emoji']}</div>
        <div style="font-size:28px; font-weight:bold; margin:10px 0; color:{meta['color']};">
            {top_label.upper()}
        </div>
        <div style="font-size:18px; color:#aaa;">
            Confidence: {top_conf:.1%}
        </div>
        <div style="font-size:13px; color:#666; margin-top:8px;">
            Duration: {duration:.1f}s | Sample Rate: {sr} Hz
        </div>
    </div>
    """

    # Waveform plot
    waveform_fig = _plot_waveform(y, sr, top_label, meta["color"])

    return label_scores, result_html, waveform_fig


def _plot_waveform(y, sr, label, color):
    """Create a small waveform + spectrogram figure for display."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 4), gridspec_kw={"height_ratios": [1, 1.5]})

    # Waveform
    t = np.linspace(0, len(y) / sr, len(y))
    axes[0].plot(t, y, color=color, linewidth=0.5, alpha=0.8)
    axes[0].fill_between(t, y, alpha=0.15, color=color)
    axes[0].set_ylabel("Amplitude", fontsize=9)
    axes[0].set_title(f"Detected: {label.upper()}", fontsize=11, fontweight="bold", color=color)
    axes[0].set_xlim(0, t[-1])
    axes[0].grid(True, alpha=0.2)

    # Spectrogram
    if HAS_LIBROSA:
        import librosa.display
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=axes[1], cmap="magma")
        axes[1].set_title("Mel Spectrogram", fontsize=10)
    else:
        # Simple spectrogram fallback
        axes[1].specgram(y, Fs=sr, cmap="magma")
        axes[1].set_ylabel("Frequency")
        axes[1].set_xlabel("Time (s)")

    plt.tight_layout()
    return fig


def _demo_predict(y: np.ndarray, sr: int) -> np.ndarray:
    """Generate plausible demo predictions based on audio characteristics."""
    # Rough heuristics on energy and zero-crossing rate
    rms = np.sqrt(np.mean(y ** 2))
    zcr = np.mean(np.abs(np.diff(np.sign(y)))) / 2

    probs = np.ones(len(EMOTION_LABELS)) * 0.05

    if rms > 0.15 and zcr > 0.15:
        probs[EMOTION_LABELS.index("angry")] = 0.45
        probs[EMOTION_LABELS.index("happy")] = 0.2
    elif rms > 0.1:
        probs[EMOTION_LABELS.index("happy")] = 0.4
        probs[EMOTION_LABELS.index("surprised")] = 0.2
    elif rms < 0.03:
        probs[EMOTION_LABELS.index("sad")] = 0.4
        probs[EMOTION_LABELS.index("calm")] = 0.25
    elif zcr > 0.12:
        probs[EMOTION_LABELS.index("fearful")] = 0.35
        probs[EMOTION_LABELS.index("surprised")] = 0.2
    else:
        probs[EMOTION_LABELS.index("neutral")] = 0.4
        probs[EMOTION_LABELS.index("calm")] = 0.25

    probs += np.random.uniform(0, 0.05, len(probs))
    probs /= probs.sum()
    return probs


# ─────────────────── BUILD GRADIO UI ───────────────────

DESCRIPTION_MD = """
# 🎤 Speech Emotion Recognition

**Hybrid CNN-RNN** on MFCC + Mel-Spectrogram features via Librosa.

Record audio with your microphone or upload a `.wav` file.  
The model predicts one of **8 emotion classes** with confidence scores.

| Feature | Detail |
|---------|--------|
| Architecture | CNN feature extractor → BiLSTM + Attention |
| Features | MFCC, Δ-MFCC, Mel-Spectrogram, Chroma, Spectral Contrast, Tonnetz, ZCR, RMS |
| Augmentation | Noise, Pitch Shift, Time Stretch, Speed Change |
| Classes | neutral, calm, happy, sad, angry, fearful, disgust, surprised |
"""

def build_app():
    """Build and return the Gradio Blocks app."""

    # Try to load model
    load_model()

    with gr.Blocks(
        title="Speech Emotion Recognition",
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="blue"),
        css="""
            .main-title { text-align: center; }
            footer { display: none !important; }
        """,
    ) as app:
        gr.Markdown(DESCRIPTION_MD)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 🎙️ Input")
                audio_mic = gr.Audio(
                    sources=["microphone", "upload"],
                    type="numpy",
                    label="Record or Upload Audio",
                )
                predict_btn = gr.Button("🔍 Analyze Emotion", variant="primary", size="lg")

                gr.Markdown("### 📝 Tips")
                gr.Markdown(
                    "- Speak clearly for 1–5 seconds\n"
                    "- Try different emotions: happy, angry, sad, surprised\n"
                    "- Supported format: WAV, MP3, OGG, FLAC\n"
                    "- Best results with minimal background noise"
                )

            with gr.Column(scale=1):
                gr.Markdown("### 📊 Results")
                result_html = gr.HTML(
                    value="<p style='text-align:center; color:#999;'>Record or upload audio to begin.</p>"
                )
                label_output = gr.Label(num_top_classes=8, label="Emotion Confidence Scores")
                waveform_plot = gr.Plot(label="Audio Visualization")

        predict_btn.click(
            fn=predict_emotion,
            inputs=[audio_mic],
            outputs=[label_output, result_html, waveform_plot],
        )

        # Examples
        gr.Markdown("---")
        gr.Markdown("### 🎬 Example Audio Files")
        gr.Markdown(
            "If you have `.wav` files in `examples/`, they will appear below. "
            "Otherwise, use the microphone to record your own."
        )
        example_dir = "examples"
        if os.path.exists(example_dir):
            example_files = [
                os.path.join(example_dir, f)
                for f in sorted(os.listdir(example_dir))
                if f.endswith((".wav", ".mp3", ".ogg"))
            ]
            if example_files:
                gr.Examples(
                    examples=[[f] for f in example_files[:6]],
                    inputs=[audio_mic],
                )

        gr.Markdown("---")
        gr.Markdown(
            "<center style='color:#888;'>Speech Emotion Recognition v2.0 | "
            "CNN-RNN · Librosa · PyTorch · Gradio</center>",
            elem_classes="footer-text",
        )

    return app


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True,
    )
