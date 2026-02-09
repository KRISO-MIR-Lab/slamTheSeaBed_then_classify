import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def generate_metadata(n_samples=90):
    """
    데이터셋 구조(3 Material x 3 Speed x 10 Trials)를 기반으로 메타데이터 생성
    가정: 데이터가 순차적으로 정렬되어 있다고 가정 (Rock->Gravel->Sand 순, 내부에서 속도 순)
    """
    # 0: Big Rock, 1: Gravel, 2: Sand
    materials = np.repeat(['Big Rock', 'Gravel', 'Sand'], 30)

    # 0.1, 0.2, 0.3 m/s
    speeds_per_mat = np.repeat(['0.1 m/s', '0.2 m/s', '0.3 m/s'], 10)
    speeds = np.tile(speeds_per_mat, 3)

    return materials, speeds

def plot_sensor_profiles(X_robot, y, materials, speeds, channel_idx=5, channel_name="Force Z"):
    """
    [시각화 1] 예시 이미지와 같은 재질/속도별 평균 신호 프로파일링
    Channel 5: End-effector Force Z (가정)
    """
    plt.figure(figsize=(12, 6))

    # 스타일 설정
    colors = {'Big Rock': 'red', 'Gravel': 'green', 'Sand': 'blue'}
    line_styles = {'0.1 m/s': ':', '0.2 m/s': '--', '0.3 m/s': '-'}

    unique_materials = ['Big Rock', 'Gravel', 'Sand']
    unique_speeds = ['0.1 m/s', '0.2 m/s', '0.3 m/s']

    # 시간축 생성 (1kHz 가정)
    time_steps = np.arange(X_robot.shape[1])

    for mat in unique_materials:
        for spd in unique_speeds:
            # 해당 조건의 인덱스 마스킹
            mask = (materials == mat) & (speeds == spd)
            data_subset = X_robot[mask, :, channel_idx]

            # 평균 신호 계산
            mean_signal = np.mean(data_subset, axis=0)

            plt.plot(time_steps, mean_signal,
                     color=colors[mat],
                     linestyle=line_styles[spd],
                     label=f"{mat} ({spd})" if mat == 'Big Rock' else "",  # 범례 간소화
                     linewidth=2)

            # (옵션) 범례를 깔끔하게 만들기 위해 Dummy plot 추가

    # 범례 커스텀
    from matplotlib.lines import Line2D
    custom_lines = [Line2D([0], [0], color='red', lw=2),
                    Line2D([0], [0], color='green', lw=2),
                    Line2D([0], [0], color='blue', lw=2),
                    Line2D([0], [0], color='black', lw=2, ls=':'),
                    Line2D([0], [0], color='black', lw=2, ls='--'),
                    Line2D([0], [0], color='black', lw=2, ls='-')]

    plt.legend(custom_lines, ['Rock', 'Gravel', 'Sand', '0.1 m/s', '0.2 m/s', '0.3 m/s'], loc='lower left')

    plt.title(f"Average Robot Signal Profile - {channel_name}", fontsize=15)
    plt.xlabel("Time Steps (ms)", fontsize=12)
    plt.ylabel("Sensor Value", fontsize=12)
    plt.grid(True, which='both', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def plot_augmentation_comparison(X_orig, X_aug, y_orig, y_aug, title="Feature Space Distribution"):
    """
    [시각화 2] 증강 전/후의 데이터 분포 변화 (PCA)
    """

    # 특징 추출 (여기서는 단순화를 위해 평균+표준편차만 사용하거나, 기존 함수 활용)
    # 시각화 속도를 위해 간단한 통계 특징 사용
    def simple_feat(X):
        return np.hstack([np.mean(X, axis=1), np.std(X, axis=1)])

    # 원본 데이터 특징
    feat_orig = simple_feat(X_orig)
    # 증강 데이터 특징
    feat_aug = simple_feat(X_aug)

    # PCA
    pca = PCA(n_components=2)
    scaler = StandardScaler()

    # 원본으로 fit
    feat_orig_scaled = scaler.fit_transform(feat_orig)
    feat_aug_scaled = scaler.transform(feat_aug)

    pca_orig = pca.fit_transform(feat_orig_scaled)
    pca_aug = pca.transform(feat_aug_scaled)  # 같은 PCA 공간에 투영

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    class_names = ['Big Rock', 'Gravel', 'Sand']
    colors = ['r', 'g', 'b']

    # 1. Original
    for i in range(3):
        idx = np.where(y_orig == i)
        axes[0].scatter(pca_orig[idx, 0], pca_orig[idx, 1], c=colors[i], label=class_names[i], alpha=0.7, edgecolor='k')
    axes[0].set_title("Original Dataset Distribution (PCA)", fontsize=14)
    axes[0].legend()
    axes[0].grid(True)

    # 2. Augmented
    # 증강 데이터는 옅게, 원본은 진하게
    for i in range(3):
        idx_aug = np.where(y_aug == i)
        axes[1].scatter(pca_aug[idx_aug, 0], pca_aug[idx_aug, 1], c=colors[i], alpha=0.1, s=10)  # 배경

        idx_orig = np.where(y_orig == i)
        axes[1].scatter(pca_orig[idx_orig, 0], pca_orig[idx_orig, 1], c=colors[i], label=class_names[i],
                        edgecolor='k')  # 전경

    axes[1].set_title("Augmented Dataset Distribution (PCA)", fontsize=14)
    axes[1].legend()
    axes[1].grid(True)

    plt.suptitle(f"{title}", fontsize=16)
    plt.show()


def plot_augmented_samples_detail(X_orig, X_aug_chunk, sample_idx=0, channel_idx=5):
    """
    [시각화 3] 특정 샘플이 어떻게 증강되었는지 시계열로 확인
    """
    plt.figure(figsize=(10, 5))

    # 증강된 샘플들 (Noise, Shift, Scaling 적용됨)
    # 로직상 augment_physically 함수가 원본 1개당 n_augment개를 생성하므로 이를 추적
    # 여기서는 시각화 예시를 위해 X_aug의 앞부분이 원본과 매칭된다고 가정하거나,
    # 실제 사용시에는 augment 함수 내부에서 plot을 찍어보는 것이 좋음.

    # 원본
    plt.plot(X_orig[sample_idx, :, channel_idx], 'k-', linewidth=2, label="Original")

    # 증강된 예시 (가상으로 그림, 실제로는 생성된 데이터를 넘겨받아야 함)
    # 코드 구조상 X_aug에서 해당 인덱스를 찾기가 까다로우므로
    # 시각화용으로 즉석에서 변형을 가해 보여주는 방식 권장

    plt.title(f"Physical Augmentation Effects (Sample {sample_idx})")
    plt.legend()
    plt.grid()
    plt.show()

