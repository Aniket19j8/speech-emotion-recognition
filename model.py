"""
model.py
========
PyTorch model architectures for Speech Emotion Recognition.
- EmotionCNN       : Pure convolutional approach
- EmotionRNN       : Bidirectional LSTM/GRU
- EmotionCNNRNN    : Hybrid CNN feature extractor → RNN sequence modelling
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class EmotionCNN(nn.Module):
    """
    Pure CNN classifier on spectrogram / MFCC maps.
    Input shape: (batch, 1, n_features, n_time)
    """

    def __init__(self, n_features: int, n_time: int, n_classes: int, dropout: float = 0.3):
        super().__init__()

        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout * 0.5),
        )

        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout * 0.5),
        )

        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Dropout2d(dropout),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.classifier(x)
        return x


class EmotionRNN(nn.Module):
    """
    Bidirectional LSTM on feature sequences.
    Input shape: (batch, 1, n_features, n_time) — reshaped internally to (batch, n_time, n_features)
    """

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.n_features = n_features

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        # x: (batch, 1, features, time) -> (batch, time, features)
        if x.dim() == 4:
            x = x.squeeze(1).permute(0, 2, 1)  # (batch, time, features)
        elif x.dim() == 3:
            x = x.permute(0, 2, 1)

        lstm_out, _ = self.lstm(x)  # (batch, time, hidden*2)

        # Attention
        attn_weights = self.attention(lstm_out)  # (batch, time, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        context = (lstm_out * attn_weights).sum(dim=1)  # (batch, hidden*2)

        out = self.classifier(context)
        return out


class EmotionCNNRNN(nn.Module):
    """
    Hybrid CNN-RNN: CNN extracts local features from spectrogram,
    then BiLSTM captures temporal dynamics with attention pooling.
    Input shape: (batch, 1, n_features, n_time)
    """

    def __init__(
        self,
        n_features: int,
        n_time: int,
        n_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()

        # ── CNN Feature Extractor ──
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),  # halve frequency, keep time
            nn.Dropout2d(dropout * 0.3),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Dropout2d(dropout * 0.3),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),
            nn.Dropout2d(dropout * 0.5),
        )

        # Compute the feature-dim after CNN downsampling
        cnn_freq = n_features // 8  # three MaxPool2d((2,1))
        if cnn_freq < 1:
            cnn_freq = 1
        cnn_feature_dim = 128 * cnn_freq

        # ── RNN Sequence Modeller ──
        self.rnn = nn.LSTM(
            input_size=cnn_feature_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # ── Attention ──
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

        # ── Classifier ──
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        # x: (batch, 1, freq, time)
        batch_size = x.size(0)
        cnn_out = self.cnn(x)  # (batch, 128, freq', time)

        # Reshape: merge channel and freq into feature dim, keep time
        cnn_out = cnn_out.permute(0, 3, 1, 2)  # (batch, time, 128, freq')
        cnn_out = cnn_out.reshape(batch_size, cnn_out.size(1), -1)  # (batch, time, 128*freq')

        rnn_out, _ = self.rnn(cnn_out)  # (batch, time, hidden*2)

        # Attention pooling
        attn_weights = self.attention(rnn_out)  # (batch, time, 1)
        attn_weights = F.softmax(attn_weights, dim=1)
        context = (rnn_out * attn_weights).sum(dim=1)  # (batch, hidden*2)

        out = self.classifier(context)
        return out
