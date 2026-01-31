import os
import numpy as np
import pandas as pd
import librosa
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy.signal import butter, lfilter
from utils.dataset import *

def detect_collision_point(force_data, threshold=1.5, drift=0.1, window_size=10):
    """
    CUSUM 알고리즘을 이용한 로봇 팔 지반 충돌 시점 검출 함수

    Args:
        force_data (np.ndarray): (N, 3) 형태의 Fx, Fy, Fz 힘 데이터 배열
        threshold (float): 충돌 판단을 위한 누적 합계 임계값
        drift (float): 노이즈 및 드리프트를 억제하기 위한 보정치 (S_S64)
        window_size (int): 초기 기동 시 데이터 안정화를 위한 윈도우 크기

    Returns:
        int: 충돌이 감지된 시점의 인덱스 (감지되지 않으면 -1)
    """
    # 1. 합성력(Resultant Force) 계산
    # FR = sqrt(Fx^2 + Fy^2 + Fz^2)
    resultant_force = np.sqrt(np.sum(np.square(force_data), axis=1))

    # 2. 데이터 정규화 (초기 정지 상태 기준 편차 제거)
    baseline = np.mean(resultant_force[:window_size])
    x = resultant_force - baseline

    # 3. CUSUM 알고리즘 적용
    g_plus = 0  # 양의 변화 누적값

    for i in range(1, len(x)):
        # 이전 단계와의 차이 계산
        s = x[i] - x[i - 1]

        # 누적 합계 업데이트: g[t] = max(g[t-1] + s[t] - drift, 0)
        g_plus = max(g_plus + s - drift, 0)

        # 임계값 초과 시 충돌 시점으로 판정
        if g_plus > threshold:
            return i

    return -1

def detect_impact_robust(force_data, window_size=500, k_sigma=10, min_duration=10):
    """
    개선된 충격 감지: 지속 시간(Duration) 검증을 통해 노이즈 오탐지 제거
    :param min_duration: 임계값을 넘는 상태가 최소 유지되어야 하는 샘플 수 (기본 5ms)
    """
    # 1. 전처리 및 TKEO 에너지 계산
    bias = np.mean(force_data[:window_size])
    signal = force_data - bias

    # TKEO 연산 (에너지 증폭)
    signal_prev = np.roll(signal, 1)
    signal_next = np.roll(signal, -1)
    # 경계값 보정
    signal_prev[0] = signal[0]
    signal_next[-1] = signal[-1]

    energy = signal**2 - signal_prev * signal_next
    energy = np.abs(energy)

    # 2. 적응형 임계값
    noise_mu = np.mean(energy[:window_size])
    noise_std = np.std(energy[:window_size])
    threshold = noise_mu + k_sigma * noise_std

    # 3. 트리거 후보군 탐색
    candidates = np.where(energy > threshold)[0]

    if len(candidates) == 0:
        return None

    # 4. 지속 시간(Duration) 필터링
    # 연속된 인덱스를 그룹화하여 길이가 min_duration 이상인 첫 그룹을 찾음
    diffs = np.diff(candidates)
    split_indices = np.where(diffs > 1)[0] + 1 # 불연속 지점 찾기
    groups = np.split(candidates, split_indices)

    valid_trigger = -1
    for group in groups:
        if len(group) >= min_duration:
            valid_trigger = group[0] # 유효한 첫 충격의 시작점
            break

    if valid_trigger == -1:
        return None # 유효한 충격 없음

    # 5. Backtracking (유효 트리거 지점부터 역탐색)
    onset_idx = valid_trigger
    backtrack_limit = noise_mu + 1.0 * noise_std

    for i in range(valid_trigger, 0, -1):
        if energy[i] < backtrack_limit:
            onset_idx = i
            break

    return onset_idx


def detect_impact_dual_threshold(force_data, high_thresh=7.0, window_size=500):
    """
        [개선된 알고리즘] 충돌 직전의 데이터를 기준으로 Baseline을 재조정(Re-centering)
        """
    # 1. 일단 전체 평균으로 대충 0점을 맞춤 (1차 보정)
    global_bias = np.mean(force_data[:50])
    signal_rough = np.abs(force_data - global_bias)

    # 2. 7N 트리거 탐색 (대략적인 충돌 위치 파악)
    trigger_indices = np.where(signal_rough > high_thresh)[0]
    if len(trigger_indices) == 0:
        return -1, None, None

    trigger_idx = trigger_indices[0]

    # ====================================================
    # [핵심] 3. Baseline 재계산 (Local Re-centering)
    # 충돌(Trigger)로부터 약 50~150샘플 전 구간을 '진짜 0점' 구간으로 봄
    # ====================================================
    lookback_start = max(0, trigger_idx - 150)
    lookback_end = max(0, trigger_idx - 50)

    # 만약 구간이 너무 짧으면(충돌이 시작하자마자 났으면) 그냥 초기 구간 사용
    if lookback_end - lookback_start < 10:
        local_bias = global_bias
        local_noise_std = np.std(force_data[:50])
    else:
        # 해당 구간의 중앙값(Median)을 사용하여 이상치(튀는 값) 무시하고 0점 잡기
        local_segment = force_data[lookback_start:lookback_end]
        local_bias = np.median(local_segment)
        local_noise_std = np.std(local_segment)

    # 4. 신호 다시 계산 (정밀 보정됨)
    # 방향성을 고려하기 위해 abs 대신 (원본 - bias) 사용하되,
    # 충돌 방향(양수/음수)에 맞춰 부호 정렬
    signal_refined = force_data - local_bias

    # 만약 충돌이 음수 방향이면 뒤집어줌
    if signal_refined[trigger_idx] < 0:
        signal_refined = -signal_refined

    # 5. Valley-Aware Backtracking (재적용)
    low_thresh = 3.0 * local_noise_std  # 노이즈의 3배
    low_thresh = max(low_thresh, 0.2)  # 최소 0.2N (더 민감하게)

    onset_idx = trigger_idx
    min_val = signal_refined[trigger_idx]

    # 상승 허용 오차 (계곡 감지용)
    rise_tolerance = max(local_noise_std * 1.5, 0.2)

    for i in range(trigger_idx, 0, -1):
        curr = signal_refined[i]

        # 바닥(0점 부근) 터치
        if curr <= low_thresh:
            onset_idx = i
            break

        # 최저점 갱신
        if curr < min_val:
            min_val = curr
            onset_idx = i

        # 계곡 건너뛰기 방지 (다시 상승하면 멈춤)
        if curr > min_val + rise_tolerance:
            break

    return onset_idx

def find_audio_onset(y, sr, backtrack_ratio=0.1):
    """
    오디오 신호의 물리적 충돌 시작점(Onset)을 정밀하게 검출합니다.
    Peak Backtracking 알고리즘을 사용하여 최대 에너지 지점에서
    역으로 추적해 실제 신호가 시작되는 시점을 찾습니다.

    Args:
        y (np.array): 오디오 시계열 데이터
        sr (int): 샘플링 레이트
        backtrack_ratio (float): 피크 대비 임계값 비율 (기본 0.1 -> 10%)
                                 이 값보다 신호가 작아지는 지점까지 역추적합니다.
    Returns:
        int: 검출된 Onset의 샘플 인덱스
    """
    # 1. 고역 통과 필터 (High-pass Filter, 300Hz)
    # 수중 청음기의 저주파 노이즈나 DC 오프셋을 제거하여 신호를 명확하게 만듭니다.
    nyq = 0.5 * sr
    b, a = butter(5, 300 / nyq, btype='high')
    y_clean = lfilter(b, a, y)

    # 2. 엔벨로프(Envelope) 계산
    # 신호를 절대값으로 바꾸고, 10ms 윈도우로 이동 평균을 구하여 포락선을 그립니다.
    window_size = int(0.01 * sr)  # 10ms window
    y_abs = np.abs(y_clean)
    envelope = np.convolve(y_abs, np.ones(window_size) / window_size, mode='same')

    # 3. 최대 에너지 지점(Peak) 탐색
    # 충돌로 인해 소리가 가장 커진 시점을 찾습니다. (기존 방식)
    peak_idx = np.argmax(envelope)
    peak_val = envelope[peak_idx]

    # 4. 역추적 (Backtracking)
    # 피크 지점에서 시간을 거슬러 올라가며, 신호가 임계값(피크의 10%) 이하로 떨어지는
    # '진짜 시작점'을 찾습니다.
    threshold = peak_val * backtrack_ratio

    # 피크 이전 구간만 추출
    pre_peak_segment = envelope[:peak_idx]

    # 임계값보다 낮은 지점들의 인덱스를 찾음
    below_thresh_indices = np.where(pre_peak_segment < threshold)[0]

    if len(below_thresh_indices) > 0:
        # 임계값 밑으로 떨어진 지점 중, 피크와 가장 가까운 지점(마지막 인덱스) 선택
        onset_idx = below_thresh_indices[-1]
    else:
        # 예외 처리: 신호가 시작부터 계속 컸다면(거의 없음) 0 반환
        onset_idx = 0

    return onset_idx

def pad_or_crop(data, target_samples, onset_idx, before_samples):
    """
    Onset 지점을 기준으로 지정한 길이에 맞춰 데이터를 추출합니다.
    """
    start_idx = onset_idx - before_samples
    end_idx = start_idx + target_samples

    pad_front = 0
    if start_idx < 0:
        pad_front = abs(start_idx)
        start_idx = 0

    pad_back = 0
    if end_idx > len(data):
        pad_back = end_idx - len(data)
        end_idx = len(data)

    segment = data[start_idx:end_idx]

    if data.ndim == 1:
        return np.pad(segment, (pad_front, pad_back), mode='constant')
    else:
        return np.pad(segment, ((pad_front, pad_back), (0, 0)), mode='constant')

def create_final_dataset(base_path, target_sr_audio, target_sr_robot=1000):
    T_BEFORE = 0.25
    T_AFTER = 0.7
    T_TOTAL = T_BEFORE + T_AFTER

    AUDIO_SAMPLES = int(T_TOTAL * target_sr_audio)
    AUDIO_BEFORE = int(T_BEFORE * target_sr_audio)

    ROBOT_SAMPLES = int(T_TOTAL * target_sr_robot)
    ROBOT_BEFORE = int(T_BEFORE * target_sr_robot)

    # 1. 재질 폴더 탐색 (Class Labeling)
    # 이름순으로 정렬하여 라벨 일관성 유지 (big_rock=0, gravel=1, sandy=2)
    material_folders = sorted([d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))])

    # 디버깅용 출력
    print(f"Found Materials (Classes): {material_folders}")

    X_audio, X_robot, Y = [], [], []
    visual_debug_list = []

    # 2. 재질별 순회 (Outer Loop)
    for label_idx, material_name in enumerate(material_folders):
        material_path = os.path.join(base_path, material_name)

        # 실험 폴더 탐색 (event_timestamps.txt가 있는 폴더만 유효한 실험으로 간주)
        potential_exp_folders = sorted(os.listdir(material_path))

        print(f"\n>>> Processing Material: {material_name} (Label: {label_idx})")

        for exp_folder in potential_exp_folders:
            folder_path = os.path.join(material_path, exp_folder)
            log_path = os.path.join(folder_path, "event_timestamps.txt")

            # 메타데이터 파일이 없으면 실험 폴더가 아니라고 판단하고 스킵
            if not os.path.exists(log_path):
                continue

            # 메타데이터 로드
            df = pd.read_csv(log_path)

            # 실험 폴더 내의 각 시도(Trial) 처리
            desc = f"  - Folder {exp_folder}"
            for _, row in tqdm(df.iterrows(), total=len(df), desc=desc, leave=True):
                if row['Success_Flag'] != 1: continue

                try:
                    # 1. Audio 처리
                    audio_path = os.path.join(folder_path, "audio", row['Audio_File'])
                    if not os.path.exists(audio_path): continue

                    y, _ = librosa.load(audio_path, sr=target_sr_audio)
                    a_onset = find_audio_onset(y, target_sr_audio)
                    audio_seg = pad_or_crop(y, AUDIO_SAMPLES, a_onset, AUDIO_BEFORE)

                    # 2. Robot 처리
                    robot_path = os.path.join(folder_path, "robot_raw", row['Robot_File'])
                    if not os.path.exists(robot_path): continue

                    r_data = np.load(robot_path)
                    force_z = r_data[:, 6]  # Fz 축
                    # r_onset = detect_impact_robust(force_z)
                    r_onset = detect_impact_dual_threshold(force_z)

                    if r_onset == -1 or r_onset is None: r_onset = ROBOT_BEFORE
                    robot_seg = pad_or_crop(r_data[:, 1:], ROBOT_SAMPLES, r_onset, ROBOT_BEFORE)

                    # 데이터 추가
                    X_audio.append(audio_seg)
                    X_robot.append(robot_seg)
                    Y.append(label_idx)  # 폴더 인덱스를 라벨로 사용

                except Exception as e:
                    print(f"Error processing {row['Audio_File']}: {e}")
                    continue

    # Numpy 배열 변환
    X_audio = np.array(X_audio)
    X_robot = np.array(X_robot)
    Y = np.array(Y)

    # 저장 경로 설정
    save_dir = os.path.join(os.getcwd(), "data_processed")
    os.makedirs(save_dir, exist_ok=True)

    np.save(os.path.join(save_dir, "X_audio.npy"), X_audio)
    np.save(os.path.join(save_dir, "X_robot.npy"), X_robot)
    np.save(os.path.join(save_dir, "y_labels.npy"), Y)
    # for idx in range (0, 90):
    #     plot_multimodal_sample(X_audio, X_robot, target_sr_audio, target_sr_robot, sample_idx=idx)

    # 결과 요약 출력
    print(f"\n" + "=" * 40)
    print(f"Dataset Created Successfully!")
    print(f"Material Classes: { {i: name for i, name in enumerate(material_folders)} }")
    print(f"Audio Shape: {X_audio.shape}")  # 예상: (90, 30400) 내외
    print(f"Robot Shape: {X_robot.shape}")  # 예상: (90, 950, 23) 내외
    print(f"Labels Shape: {Y.shape}")  # 예상: (90,)
    print(f"=" * 40)

if __name__ == "__main__":
    BASE_PATH = os.path.join(os.getcwd(), "data_raw")
    create_final_dataset(BASE_PATH, target_sr_audio=128000, target_sr_robot=1000)
