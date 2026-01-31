import os.path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import librosa
from src.models import *

# 1. 데이터 로드
data_audio_path = os.path.join("data_processed", "X_audio.npy")
data_robot_path = os.path.join("data_processed", "X_robot.npy")
data_label_path = os.path.join("data_processed", "y_labels.npy")
X_audio = np.load(data_audio_path)
X_robot = np.load(data_robot_path)
y_labels = np.load(data_label_path)

print(f"Original Audio Shape: {X_audio.shape}")  # (90, 121600)
print(f"Original Robot Shape: {X_robot.shape}")  # (90, 950, 23)

# 2. 전처리 (Preprocessing)

# 2-A. Audio: Mel-Spectrogram 변환
# 샘플링 레이트 가정 (약 128kHz)
fs = 121600 // 0.95
n_fft = 2048
hop_length = 512
n_mels = 64


def preprocess_audio(audio_data):
    mel_specs = []
    for i in range(len(audio_data)):
        # 오디오 신호 -> Mel-Spectrogram
        S = librosa.feature.melspectrogram(y=audio_data[i], sr=fs, n_fft=n_fft,
                                           hop_length=hop_length, n_mels=n_mels)
        S_dB = librosa.power_to_db(S, ref=np.max)
        mel_specs.append(S_dB)
    return np.array(mel_specs)  # Shape: (90, n_mels, time_steps)


X_audio_spec = preprocess_audio(X_audio)
# 채널 차원 추가 (Batch, 1, Freq, Time) -> 이미지처럼 처리
X_audio_spec = X_audio_spec[:, np.newaxis, :, :]
print(f"Processed Audio (Spec) Shape: {X_audio_spec.shape}")

# 2-B. Robot: 정규화 (Standardization)
# (Samples, Time, Features) -> Reshape -> Scaler -> Reshape
N, T, F = X_robot.shape
X_robot_reshaped = X_robot.reshape(-1, F)
scaler = StandardScaler()
X_robot_scaled = scaler.fit_transform(X_robot_reshaped).reshape(N, T, F)
# PyTorch 1D CNN을 위해 (Batch, Features, Time) 순서로 변경 (Transpose)
X_robot_final = X_robot_scaled.transpose(0, 2, 1)
print(f"Processed Robot Shape: {X_robot_final.shape}")

# 4. 학습 준비 (K-Fold Validation 권장)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
k_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# 예시: 첫 번째 Fold에 대해서만 실행
train_idx, val_idx = next(k_fold.split(X_audio_spec, y_labels))

# Tensor 변환
train_audio = torch.tensor(X_audio_spec[train_idx], dtype=torch.float32).to(device)
train_robot = torch.tensor(X_robot_final[train_idx], dtype=torch.float32).to(device)
train_y = torch.tensor(y_labels[train_idx], dtype=torch.long).to(device)

val_audio = torch.tensor(X_audio_spec[val_idx], dtype=torch.float32).to(device)
val_robot = torch.tensor(X_robot_final[val_idx], dtype=torch.float32).to(device)
val_y = torch.tensor(y_labels[val_idx], dtype=torch.long).to(device)

# 모델 초기화
model_type = 'audio'  # 'audio', 'robot', 'multimodal' 중 선택

# 모델 초기화
if model_type == 'audio':
    model = AudioClassifier(num_classes=3).to(device)
    train_input = train_audio # (Audio 데이터만 입력)
    val_input = val_audio
elif model_type == 'robot':
    model = RobotClassifier(num_classes=3).to(device)
    train_input = train_robot # (Robot 데이터만 입력)
    val_input = val_robot
else:
    model = MultimodalClassifier(num_classes=3).to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)

# 학습 루프 (간소화)
print("\nStart Training...")
for epoch in range(100):  # Epoch 수는 데이터에 따라 조절
    model.train()
    optimizer.zero_grad()

    if model_type == 'audio':
        outputs = model(train_audio)
    elif model_type == 'robot':
        outputs = model(train_robot)
    else:
        outputs = model(train_audio, train_robot)
    loss = criterion(outputs, train_y)

    loss.backward()
    optimizer.step()

    if (epoch + 1) % 5 == 0:
        model.eval()
        with torch.no_grad():

            if model_type == 'audio':
                val_out = model(val_audio)
            elif model_type == 'robot':
                val_out = model(val_robot)
            else:
                val_out = model(val_audio, val_robot)

            val_pred = torch.argmax(val_out, dim=1)
            acc = (val_pred == val_y).float().mean()
            print(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}, Val Acc: {acc.item():.4f}")

print("Training setup complete.")