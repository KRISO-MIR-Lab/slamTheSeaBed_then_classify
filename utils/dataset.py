import os
import numpy as np
import pandas as pd
import librosa
import matplotlib.pyplot as plt
def plot_all_audio_onsets(debug_data, sr):
    """
    수집된 모든 오디오 파일의 Onset 검출 결과를 시각화합니다.

    Args:
        debug_data (list): [(filename, audio_array, onset_index), ...] 형태의 리스트
        sr (int): 샘플링 레이트
    """
    num_files = len(debug_data)
    if num_files == 0:
        print("시각화할 데이터가 없습니다.")
        return

    # 1. 가장 긴 오디오 길이를 찾아 X축 기준 설정
    max_len = max([len(d[1]) for d in debug_data])
    max_time = max_len / sr

    # 2. 동적 그래프 생성 (파일 개수만큼 행 생성)
    # 파일이 너무 많으면 높이를 조절합니다. (행당 2인치)
    fig, axes = plt.subplots(num_files, 1, figsize=(12, 2 * num_files), sharex=True, constrained_layout=True)

    # 파일이 1개일 경우 axes가 배열이 아니므로 리스트로 변환
    if num_files == 1:
        axes = [axes]

    print(f"\nGenerating alignment plots for {num_files} files...")

    for i, (fname, y, onset_idx) in enumerate(debug_data):
        ax = axes[i]

        # 시간축 생성
        t = np.linspace(0, len(y) / sr, len(y))
        onset_time = onset_idx / sr

        # 파형 그리기
        ax.plot(t, y, color='black', linewidth=0.8)

        # Onset 지점 (빨간 점선)
        ax.axvline(x=onset_time, color='red', linestyle='--', linewidth=1.5)

        # 좌측 하단 텍스트 (검출 시간)
        # transform=ax.transAxes를 사용하여 데이터 스케일과 무관하게 위치 고정 (좌측 하단)
        ax.text(0.01, 0.05, f"Detected: {onset_time:.4f} sec",
                transform=ax.transAxes, color='red', fontsize=10, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))

        # y축 라벨에 파일명 표시 (너무 길면 자르기)
        short_name = fname[-15:] if len(fname) > 15 else fname
        ax.set_ylabel(short_name, rotation=0, labelpad=40, fontsize=9)

        # 배경 그리드
        ax.grid(True, alpha=0.3)

    # X축 설정 (가장 긴 파일 기준)
    plt.xlim(0, max_time)
    plt.xlabel("Time (seconds)")
    plt.suptitle(f"Audio Onset Detection Alignment (Total {num_files} files)", fontsize=16)

    # 이미지 저장 및 출력
    save_path = "onset_alignment_check.png"
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved to {save_path}")
    plt.show()

def plot_multimodal_sample(x_audio, x_robot, sr_audio, sr_robot, sample_idx):
    """
    추출된 데이터셋의 특정 샘플을 시각화하여 동기화 상태를 점검합니다.
    """
    # 시간축 생성 (총 0.95초)
    t_audio = np.linspace(0, len(x_audio[sample_idx]) / sr_audio, len(x_audio[sample_idx]))
    t_robot = np.linspace(0, len(x_robot[sample_idx]) / sr_robot, len(x_robot[sample_idx]))

    # 로봇 데이터에서 Fz 추출 (r_data[:, 1:]을 했으므로 원본 6번은 현재 5번 인덱스)
    fz = np.abs(x_robot[sample_idx, :, 5])
    audio_signal = x_audio[sample_idx]

    # 그래프 생성
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

    # 1. 음향 신호 Plot
    ax1.plot(t_audio, audio_signal, color='blue', alpha=0.7, label='Audio Amplitude')
    ax1.axvline(x=0.25, color='red', linestyle='--', label='Impact Alignment (0.25s)')
    ax1.set_ylabel('Amplitude')
    ax1.set_title(f'Sample {sample_idx} - Audio Signal')
    ax1.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)

    # 2. 로봇 수직 항력(Fz) Plot
    ax2.plot(t_robot, fz, color='green', linewidth=2, label='Vertical Force (Fz)')
    ax2.axvline(x=0.25, color='red', linestyle='--', label='Impact Alignment (0.25s)')
    ax2.set_ylabel('Force (N)')
    ax2.set_xlabel('Time (seconds)')
    ax2.set_title(f'Sample {sample_idx} - Proprioceptive Force (Fz)')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'verification_sample_{sample_idx}.png')
    plt.show()


def plot_short_segments(debug_data, sr, duration=6.0, pre_onset=2.0):
    """
    Onset 지점을 기준으로 지정된 시간만큼 잘라서 정렬하여 시각화합니다.

    Args:
        debug_data (list): [(filename, audio_array, onset_index), ...]
        sr (int): 샘플링 레이트
        duration (float): 시각화할 전체 윈도우 길이 (초 단위, 기본 6초)
        pre_onset (float): Onset 이전에 보여줄 시간 (초 단위, 기본 2초)
                           -> 결과적으로 Onset은 항상 2.0초 지점에 찍힙니다.
    """
    num_files = len(debug_data)
    if num_files == 0:
        print("시각화할 데이터가 없습니다.")
        return

    # 그래프 생성 (행당 높이 2인치)
    fig, axes = plt.subplots(num_files, 1, figsize=(12, 2 * num_files), sharex=True)
    if num_files == 1: axes = [axes]

    # 레이아웃 간격 조정
    plt.subplots_adjust(hspace=0.5)

    print(f"\nGenerating short segment plots ({duration}s window)...")

    # 시각화용 샘플 수 계산
    window_samples = int(duration * sr)
    pre_samples = int(pre_onset * sr)

    for i, (fname, y, onset_idx) in enumerate(debug_data):
        ax = axes[i]

        # 1. 데이터 슬라이싱 (Onset 기준으로 앞뒤 추출)
        # 원본에서의 시작/끝 인덱스 계산
        start_idx = onset_idx - pre_samples
        end_idx = start_idx + window_samples

        # 2. 패딩 처리 (인덱스가 범위를 벗어날 경우 0으로 채움)
        # 이를 통해 Onset 위치를 시각화 윈도우 내 고정된 위치에 맞춥니다.
        pad_front = 0
        pad_back = 0

        # 앞부분이 잘리는 경우 (시작하자마자 Onset이 있는 경우)
        if start_idx < 0:
            pad_front = abs(start_idx)
            start_idx = 0

        # 뒷부분이 모자란 경우
        if end_idx > len(y):
            pad_back = end_idx - len(y)
            end_idx = len(y)

        segment = y[start_idx:end_idx]

        # 패딩 적용
        if pad_front > 0 or pad_back > 0:
            segment = np.pad(segment, (pad_front, pad_back), mode='constant')

        # 3. 시간축 생성 (0초 ~ duration초)
        t = np.linspace(0, duration, len(segment))

        # 4. 그래프 그리기
        ax.plot(t, segment, color='black', linewidth=0.8)

        # Onset 지점 표시 (항상 pre_onset 시간, 즉 2.0초 지점)
        ax.axvline(x=pre_onset, color='red', linestyle='--', linewidth=1.5)

        # 텍스트 정보 표시
        ax.text(0.01, 0.85, f"File: {fname}", transform=ax.transAxes, fontsize=9, fontweight='bold')
        ax.text(0.01, 0.1, f"Onset aligned at {pre_onset}s", transform=ax.transAxes, color='red', fontsize=8)

        ax.set_ylabel("Amplitude", fontsize=8)
        ax.grid(True, alpha=0.3)

    # 공통 X축 설정
    axes[-1].set_xlabel("Time (seconds) - Relative to Window Start")
    plt.suptitle(f"Aligned Onset Check ({duration}s window, Onset at {pre_onset}s)", fontsize=14, y=1.00)  # 제목 위치 조정

    plt.tight_layout()
    plt.savefig("onset_check_short.png", dpi=150)
    print("Plot saved to 'onset_check_short.png'")
    plt.show()