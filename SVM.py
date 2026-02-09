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
from sklearn.decomposition import PCA
import librosa
import warnings
from utils.viz import *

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

    retVal_audio = np.concatenate(X_audio_aug, axis=0)
    retVal_robot = np.concatenate(X_robot_aug, axis=0)
    retVal_label = np.concatenate(y_aug, axis=0)
    print(f"[Augmentation] Finished data augmentation")
    print(f"[Augmentation] Audio: {retVal_audio.shape}")
    print(f"[Augmentation] Robot: {retVal_robot.shape}")
    print(f"[Augmentation] Label: {retVal_label.shape}")

    return retVal_audio, retVal_robot, retVal_label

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
    고유수용 정보에서 물리적으로 유의미한 채널만 선별하여 특징 추출 (최적화 버전)

    Selected Channels (Total 13):
    - 3~5  : End-effector External Force (x,y,z) -> 표면 반발력
    - 6~8  : End-effector Moment (x,y,z)        -> 비틀림/마찰
    - 16~22: Joint Torque (7 joints)            -> 관절 부하

    Selected Stats (Total 3):
    - Mean, Std, PTP (Peak-to-Peak)

    Returns:
    --------
    prop_features : np.ndarray
        [n_samples, 13_channels * 3_stats] = 39 Dimensions
    """
    prop_features = []

    # 유의미한 채널 인덱스 미리 정의
    # 3~8 (Force, Moment), 16~22 (Torque)
    target_indices = np.concatenate([np.arange(3, 9), np.arange(16, 23)])

    for signal in X_proprioceptive:
        # signal shape: (Time, 23)

        # 1. 물리적으로 중요한 채널만 선택 (Position 제외)
        sig_selected = signal[:, target_indices]  # (Time, 13)

        # 2. 통계량 추출 (Min/Max 제외, 강건한 지표만 사용)
        mean = np.mean(sig_selected, axis=0)
        std = np.std(sig_selected, axis=0)
        ptp = np.ptp(sig_selected, axis=0)  # Peak to Peak (Max - Min)

        # 3. 특징 결합: 13*3 = 39차원
        feature = np.concatenate([mean, std, ptp])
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


def evaluate_model(model, X_test, y_test, class_names, title="Model"):
    """
    단일 모델 평가 및 시각화 헬퍼 함수
    """
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n[{title} Evaluation]")
    print(f" > Accuracy: {acc:.4f}")
    print(classification_report(y_test, y_pred, target_names=class_names))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(f'Confusion Matrix - {title}')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.show()
    return acc

# ============================================================================
# PART 4: 메인 실행 (학습 및 평가)
# ============================================================================

def main():
    # 1. 데이터 로드
    X_audio_raw, X_prop_raw, y_raw = load_data()
    class_names = ['Big Rock', 'Gravel', 'Sand']

    materials, speeds = generate_metadata(len(y_raw))

    print("Visualizing Signal Profiles...")
    plot_sensor_profiles(X_prop_raw, y_raw, materials, speeds, channel_idx=5, channel_name="End-Effector Force Z")

    # 2. 데이터 분할 (6:2:2)
    print("\n[Data Split Setup]")
    # Step 1: Test set 분리 (20%)
    (X_aud_temp, X_aud_test,
     X_prop_temp, X_prop_test,
     y_temp, y_test) = train_test_split(
        X_audio_raw, X_prop_raw, y_raw, test_size=0.4, random_state=42, stratify=y_raw
    )
    # Step 2: Train/Val 분리 (남은 것의 25% = 전체의 20%)
    (X_aud_train_orig, X_aud_val,
     X_prop_train_orig, X_prop_val,
     y_train_orig, y_val) = train_test_split(
        X_aud_temp, X_prop_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
    )

    print(f" - Train (Before Aug): {len(y_train_orig)}")
    print(f" - Validation      : {len(y_val)}")
    print(f" - Test            : {len(y_test)}")

    # 3. 학습 데이터 증강 (Train Set Only)
    X_aud_train, X_prop_train, y_train = augment_physically(
        X_aud_train_orig, X_prop_train_orig, y_train_orig, n_augment=6
    )

    # X_aud_test, X_prop_test, y_test = augment_physically(
    #     X_aud_test, X_prop_test, y_test, n_augment=2
    # )

    # 4. 특징 추출
    print("\n[Feature Extraction]")
    feat_aud_train = extract_mfcc_features(X_aud_train)
    feat_aud_val = extract_mfcc_features(X_aud_val)
    feat_aud_test = extract_mfcc_features(X_aud_test)

    feat_prop_train = extract_robot_features(X_prop_train)
    feat_prop_val = extract_robot_features(X_prop_val)
    feat_prop_test = extract_robot_features(X_prop_test)

    # 5. 전처리 및 독립 모델 학습
    print("\n[Training Independent Expert Models]")

    # --- (A) Audio Model (PCA + SVM) ---
    scaler_aud = StandardScaler()
    pca_aud = PCA(n_components=10, random_state=42)

    X_aud_train_proc = pca_aud.fit_transform(scaler_aud.fit_transform(feat_aud_train))
    X_aud_val_proc = pca_aud.transform(scaler_aud.transform(feat_aud_val))
    X_aud_test_proc = pca_aud.transform(scaler_aud.transform(feat_aud_test))

    svm_aud = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    svm_aud.fit(X_aud_train_proc, y_train)

    # --- (B) Proprioception Model (Scaler + SVM) ---
    scaler_prop = StandardScaler()
    X_prop_train_proc = scaler_prop.fit_transform(feat_prop_train)
    X_prop_val_proc = scaler_prop.transform(feat_prop_val)
    X_prop_test_proc = scaler_prop.transform(feat_prop_test)

    svm_prop = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True, random_state=42)
    svm_prop.fit(X_prop_train_proc, y_train)

    # 6. [NEW] 단일 모델 성능 상세 평가 (Single Model Evaluation)
    print("\n" + "=" * 50)
    print("[Single Model Performance Evaluation]")
    print("=" * 50)

    evaluate_model(svm_aud, X_aud_test_proc, y_test, class_names, title="Audio Only")
    evaluate_model(svm_prop, X_prop_test_proc, y_test, class_names, title="Proprioception Only")

    # 7. Late Fusion 최적화 (Validation Set)
    print("\n[Optimizing Fusion Weights on Validation Set]")

    prob_aud_val = svm_aud.predict_proba(X_aud_val_proc)
    prob_prop_val = svm_prop.predict_proba(X_prop_val_proc)

    best_alpha = 0.0
    best_val_acc = 0.0
    alphas = np.linspace(0, 1, 21)

    for alpha in alphas:
        prob_fusion = (alpha * prob_aud_val) + ((1 - alpha) * prob_prop_val)
        y_pred_fusion = np.argmax(prob_fusion, axis=1)
        val_acc = accuracy_score(y_val, y_pred_fusion)

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_alpha = alpha

    print(f" > Best Weight Found: Audio({best_alpha:.2f}) : Prop({1 - best_alpha:.2f})")

    # 8. 최종 앙상블 평가 (Test Set)
    print("\n" + "=" * 50)
    print("[Final Ensemble Evaluation]")
    print("=" * 50)

    prob_aud_test = svm_aud.predict_proba(X_aud_test_proc)
    prob_prop_test = svm_prop.predict_proba(X_prop_test_proc)

    prob_final = (best_alpha * prob_aud_test) + ((1 - best_alpha) * prob_prop_test)
    y_pred_final = np.argmax(prob_final, axis=1)

    final_acc = accuracy_score(y_test, y_pred_final)
    # print(f" > Ensemble Test Accuracy: {final_acc:.4f}")
    #
    # print("\n[Ensemble Classification Report]")
    # print(classification_report(y_test, y_pred_final, target_names=class_names))
    #
    # cm = confusion_matrix(y_test, y_pred_final)
    # plt.figure(figsize=(6, 5))
    # sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
    #             xticklabels=class_names, yticklabels=class_names)
    # plt.title(f'Ensemble Fusion (Audio={best_alpha:.2f}, Prop={1 - best_alpha:.2f})')
    # plt.ylabel('Actual')
    # plt.xlabel('Predicted')
    # plt.tight_layout()
    # plt.show()
    for name, model, dim in [("Audio SVM", svm_aud, 10), ("Robot SVM", svm_prop, 39)]:
        n_sv = model.support_.shape[0]  # 총 서포트 벡터 개수
        # 계산: (SV 차원) + (Dual Coefs) + (Intercepts) + (Prob params)
        total_params = (n_sv * dim) + (n_sv * (3 - 1)) + 3 + 6

        print(f"[{name}]")
        print(f" - Input Dimension: {dim}")
        print(f" - Number of Support Vectors: {n_sv}")
        print(f" - Total Learned Parameters: {total_params}")
        print("-" * 30)

if __name__ == "__main__":
    main()