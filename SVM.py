"""
음향-고유수용정보 기반 지표면 분류 SVM 분류기 (수정 버전)
Enhanced SVM Classifier for Substrate Classification (Corrected Proprioception)
Author: Researcher
Date: 2026-02-01
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (confusion_matrix, classification_report, accuracy_score,
                             precision_score, recall_score, f1_score)
import librosa
import warnings

warnings.filterwarnings('ignore')


def augment_physically(X_audio, X_robot, y, n_augment=4):
    """
    전체 시계열을 유지하면서 물리적 변형을 가해 데이터 증강
    - Noise Injection: 센서 노이즈 시뮬레이션
    - Magnitude Scaling: 충돌 강도 변화 시뮬레이션

    Returns:
        Augmented Dataset (Original + Noise + Scaled versions)
    """
    print(f"[Augmentation] Generating x{1 + n_augment * 2} data using Physical Variations...")

    X_audio_aug = [X_audio]
    X_robot_aug = [X_robot]
    y_aug = [y]

    for _ in range(n_augment):
        # 1. Time Shift (시간축 미세 이동)
        shift = np.random.randint(-5, 5)  # 5프레임 정도 미세 이동
        X_robot_shift = np.roll(X_robot, shift, axis=1)
        X_audio_shift = np.roll(X_audio, shift * 10, axis=1)  # 오디오 샘플링 레이트가 높다고 가정

        # 2. Adaptive Noise (신호 대비 노이즈 비중 조절)
        # 로봇: 채널별 특성을 반영한 노이즈
        noise_robot = np.random.normal(0, 0.03, X_robot.shape) * (np.std(X_robot, axis=1, keepdims=True) + 1e-6)

        # 3. Scaling (더 넓은 범위 권장)
        scale = np.random.uniform(0.8, 1.2)

        # 적용 (Shift된 데이터에 노이즈와 스케일 동시 적용 가능)
        X_robot_final = (X_robot_shift + noise_robot) * scale
        X_audio_final = (X_audio_shift + np.random.normal(0, 0.002, X_audio.shape)) * scale

        X_audio_aug.append(X_audio_final)
        X_robot_aug.append(X_robot_final)
        y_aug.append(y)

    return np.concatenate(X_audio_aug, axis=0), np.concatenate(X_robot_aug, axis=0), np.concatenate(y_aug, axis=0)

# ============================================================================
# PART 1: 특징 추출 함수 (MFCC + 고유수용 23채널)
# ============================================================================

def extract_mfcc_features(X_audio, sr=128000, n_mfcc=13):
    """
    음향 신호에서 MFCC 특징 추출
    """
    mfcc_features = []

    for signal in X_audio:
        # float32 변환
        sig_float = signal.astype(float)

        # MFCC 계산
        mfcc = librosa.feature.mfcc(y=sig_float, sr=sr, n_mfcc=n_mfcc)

        # MFCC 통계
        mfcc_mean = np.mean(mfcc, axis=1)

        # Delta (속도) 계산
        delta = librosa.feature.delta(mfcc)
        delta_mean = np.mean(delta, axis=1)

        # 특징 결합: [mfcc_mean(13) + delta_mean(13)] = 26D
        feature = np.concatenate([mfcc_mean, delta_mean])
        mfcc_features.append(feature)

    return np.array(mfcc_features)

def extract_robot_features(X_proprioceptive):
    """
    고유수용 정보에서 통계 특징 추출 (수정됨: 23채널)

    Data Structure (23 channels):
    - 0~2  : End-effector Position (x,y,z)
    - 3~5  : End-effector External Force (x,y,z)
    - 6~8  : End-effector Moment (x,y,z)
    - 9~15 : Joint Position (7 joints)
    - 16~22: Joint Torque (7 joints)

    Returns:
    --------
    prop_features : np.ndarray
        통계 특징 [n_samples, 23_channels * 5_stats] = 115D
    """
    prop_features = []

    for signal in X_proprioceptive:
        # signal shape: (Time, 23)

        # 각 채널별 통계량 계산
        mean = np.mean(signal, axis=0)
        std = np.std(signal, axis=0)
        max_val = np.max(signal, axis=0)
        min_val = np.min(signal, axis=0)
        ptp = max_val - min_val  # Peak-to-peak

        # 특징 결합: [mean(23) + std(23) + max(23) + min(23) + ptp(23)]
        # Total Dimension: 23 * 5 = 115
        feature = np.concatenate([mean, std, max_val, min_val, ptp])
        prop_features.append(feature)

    return np.array(prop_features)

def load_data():
    """
    데이터 로드 (파일명 수정됨)
    """
    print("=" * 70)
    print("[1단계] 데이터 로드 중...")
    print("=" * 70)

    X_audio = np.load(os.path.join("data_processed","X_audio.npy"))
    X_proprioceptive = np.load(os.path.join("data_processed","X_robot.npy"))
    y_labels = np.load(os.path.join("data_processed","y_labels.npy"))

    print(f"Audio          : {X_audio.shape}")
    print(f"Proprioceptive : {X_proprioceptive.shape}")
    print(f"Labels         : {y_labels.shape}")
    print(f"Class distribution: {np.bincount(y_labels)}")
    print()

    return X_audio, X_proprioceptive, y_labels

def prepare_features(X_audio, X_proprioceptive, feature_type='combined'):
    print(f"[Feature Extraction] Mode: {feature_type}")

    # 1. Audio Features
    X_mfcc = extract_mfcc_features(X_audio, sr=128000, n_mfcc=13)

    # 2. Proprioceptive Features
    X_prop = extract_robot_features(X_proprioceptive)

    if feature_type == 'audio':
        X_features = X_mfcc
    elif feature_type == 'proprioceptive':
        X_features = X_prop
    elif feature_type == 'combined':
        X_features = np.hstack([X_mfcc, X_prop])

    print(f" -> Output Feature Shape: {X_features.shape}")
    return X_features


# ============================================================================
# PART 4: 메인 실행 (학습 및 평가)
# ============================================================================

def main():
    # 1. 데이터 로드 (원본 90개)
    X_audio_raw, X_prop_raw, y_raw = load_data()

    # 2. 데이터 분할 로직 (6:2:2 비율)
    # 1단계: 먼저 전체에서 20%를 Test 세트로 분리
    (X_aud_temp, X_aud_test,
     X_prop_temp, X_prop_test,
     y_temp, y_test) = train_test_split(
        X_audio_raw, X_prop_raw, y_raw, test_size=0.5, random_state=42, stratify=y_raw
    )

    # 2단계: 남은 80%를 다시 Train(60%)과 Valid(20%)로 분리
    # (전체의 20%를 얻기 위해 남은 것의 25%를 선택: 0.8 * 0.25 = 0.2)
    (X_aud_train_orig, X_aud_val,
     X_prop_train_orig, X_prop_val,
     y_train_orig, y_val) = train_test_split(
        X_aud_temp, X_prop_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    print(f"Data Split Summary:")
    print(f" - Train (Original): {len(y_train_orig)}")
    print(f" - Validation      : {len(y_val)}")
    print(f" - Test            : {len(y_test)}")

    # 3. 오직 Train 세트에 대해서만 증강 수행
    X_aud_train, X_prop_train, y_train = augment_physically(
        X_aud_train_orig, X_prop_train_orig, y_train_orig, n_augment=10
    )

    print("\n[Evaluation on Validation & Test Set]")
    modes = ['audio', 'proprioceptive', 'combined']

    for mode in modes:
        print(f"\n--- Mode: {mode.upper()} ---")

        # 특징 추출 (Train, Valid, Test 모두 수행)
        X_train_feat = prepare_features(X_aud_train, X_prop_train, mode)
        X_val_feat = prepare_features(X_aud_val, X_prop_val, mode)
        X_test_feat = prepare_features(X_aud_test, X_prop_test, mode)

        # 정규화 (Train 기준으로 Fit)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_feat)
        X_val_scaled = scaler.transform(X_val_feat)  # Valid에 적용
        X_test_scaled = scaler.transform(X_test_feat)  # Test에 적용

        # 모델 학습
        svm = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
        svm.fit(X_train_scaled, y_train)

        # 결과 확인
        y_val_pred = svm.predict(X_val_scaled)
        y_test_pred = svm.predict(X_test_scaled)

        val_acc = accuracy_score(y_val, y_val_pred)
        test_acc = accuracy_score(y_test, y_test_pred)

        print(f" > Validation Accuracy: {val_acc:.4f}")
        print(f" > Test Accuracy      : {test_acc:.4f}")

        if mode == 'combined':
            print("\n[Final Test Set Classification Report]")
            print(classification_report(y_test, y_test_pred))

            # Confusion Matrix (Test Set 기준)
            cm = confusion_matrix(y_test, y_test_pred)
            plt.figure(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
            plt.title(f'Confusion Matrix (Test) - {mode}')
            plt.show()


if __name__ == "__main__":
    main()