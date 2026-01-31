import numpy as np
import torch
import torch.nn as nn


class AudioClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(AudioClassifier, self).__init__()

        # 2D CNN Feature Extractor (기존 Audio Branch와 동일 구성)
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # (Batch, 64, 1, 1)로 변환
            nn.Flatten()
        )

        # Classifier Head
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        out = self.classifier(x)
        return out


class RobotClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(RobotClassifier, self).__init__()

        # 1D CNN Feature Extractor (기존 Robot Branch와 동일 구성)
        self.features = nn.Sequential(
            # Input Channels: 23 (Joint angles, Torques, Currents, etc.)
            nn.Conv1d(23, 32, kernel_size=64, padding=2),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=16, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # (Batch, 64, 1)로 변환
            nn.Flatten()
        )

        # Classifier Head
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        out = self.classifier(x)
        return out

class MultimodalClassifier(nn.Module):
    def __init__(self, num_classes=3):
        super(MultimodalClassifier, self).__init__()

        # --- Audio Stream (2D CNN for Spectrogram) ---
        self.audio_branch = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # 결과를 (Batch, 64, 1, 1)로 압축
            nn.Flatten()  # (Batch, 64)
        )

        # --- Robot Stream (1D CNN for Time-series) ---
        self.robot_branch = nn.Sequential(
            nn.Conv1d(23, 32, kernel_size=5, padding=2),  # In_channels=23
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),  # 결과를 (Batch, 64, 1)로 압축
            nn.Flatten()  # (Batch, 64)
        )

        # --- Fusion Layer ---
        self.fusion = nn.Sequential(
            nn.Linear(64 + 64, 64),  # Audio features + Robot features
            nn.ReLU(),
            nn.Dropout(0.5),  # 과적합 방지
            nn.Linear(64, num_classes)
        )

    def forward(self, x_audio, x_robot):
        feat_audio = self.audio_branch(x_audio)
        feat_robot = self.robot_branch(x_robot)

        # 특징 결합
        combined = torch.cat((feat_audio, feat_robot), dim=1)
        out = self.fusion(combined)
        return out
