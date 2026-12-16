import os
import sys
import time
import json
import numpy as np
import pandas as pd
import shutil
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
from datetime import datetime

# -----------------------------------------------------------
# [경로 설정] Platform3 라이브러리 로드 (형제 폴더 접근)
# -----------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)

# 1. Robot Lib
sys.path.append(os.path.join(current_dir, "robotArm_python"))
from robotArm_python.knock_impulse_aware import ImpactAwareStriker

# 2. Acoustic Lib
sys.path.append(os.path.join(current_dir, "Platform3_Stream_api_develop"))
from Platform3_Stream_api_develop.audio_stream import AcousticSessionRecorder

# -----------------------------------------------------------
# 저장 경로 규칙
# -----------------------------------------------------------
# dataset_bringup.py가 재질 폴더를 이름순(big_rock=0, gravel=1, sandy=2)으로 읽으므로
# 분류 대상 재질은 반드시 이 세 이름의 폴더에만 저장한다.
MATERIALS = ("big_rock", "gravel", "sandy")

def default_data_root():
    return os.path.join(os.path.dirname(current_dir), 'data_new')

def material_subdir(material):
    """재질 이름 -> data_root 아래 하위 폴더."""
    if material in MATERIALS or material == "nocontact":
        return material
    # 그 외(예: rock_in_gravel_box)는 재질 폴더와 섞이지 않게 extra/ 아래에 둔다
    return os.path.join("extra", material if material else "unlabeled")

# -----------------------------------------------------------
# 작업 자세 회전 (1번 조인트를 정면에서 돌려 놓고 실험하는 경우)
# -----------------------------------------------------------
# 위치와 자세는 모두 1차 실험 기준(정면, x축 방향)으로 정의하고,
# 실제 로봇에 보낼 때만 베이스 z축으로 base_yaw_deg 만큼 돌린다.
JOINT1_START_TOLERANCE = 0.5   # [rad] 시작 시 1번 조인트가 작업 자세에서 이보다 멀면 움직이지 않는다

def rotate_about_base_z(pos, yaw_deg):
    yaw = np.radians(yaw_deg)
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([c*pos[0] - s*pos[1], s*pos[0] + c*pos[1], pos[2]])

def yawed_q(q, yaw_deg):
    """관절 자세에서 1번 조인트만 yaw_deg 만큼 돌린다."""
    q = list(q)
    q[0] += np.radians(yaw_deg)
    return tuple(q)

def check_joint1_start(current_q, target_q, yaw_deg):
    """현재 1번 조인트가 작업 자세와 크게 다르면 팔이 크게 휘둘러지므로 움직이기 전에 중단한다."""
    diff = abs(current_q[0] - target_q[0])
    if diff > JOINT1_START_TOLERANCE:
        raise SystemExit(
            f"[Abort] 현재 1번 조인트 {np.degrees(current_q[0]):.1f} deg 가 작업 자세 "
            f"{np.degrees(target_q[0]):.1f} deg (--yaw_deg {yaw_deg:g}) 와 {np.degrees(diff):.1f} deg 차이납니다. "
            f"로봇은 움직이지 않았습니다. --yaw_deg 값과 로봇 자세를 확인하세요. "
            f"(팔이 그만큼 돌아가도 안전하면 --skip_pose_check)")

# -----------------------------------------------------------
# 하이드로폰 샘플링 확인
# -----------------------------------------------------------
def probe_audio_sample_rate(recorder, expected_sr, timeout=5.0):
    """
    스트림을 잠깐 열어 장치의 실제 샘플링 주파수를 확인한다 (로봇을 움직이기 전에 호출).
    데이터가 오지 않거나 expected_sr 와 다르면 SystemExit 로 중단한다. expected_sr 가 0 이면 검사하지 않는다.
    """
    if not expected_sr:
        return None
    temp_wav_path = recorder.start(session_name="sr_probe")
    got_packet = recorder.wait_for_first_packet(timeout=timeout)
    recorder.stop()
    if temp_wav_path and os.path.exists(temp_wav_path):
        os.remove(temp_wav_path)
    if not got_packet:
        raise SystemExit(f"[Abort] 하이드로폰({recorder.host_ip})에서 데이터가 오지 않습니다. "
                         f"로봇은 움직이지 않았습니다. 연결을 확인하세요.")
    actual_sr = recorder.meta.get('sample_rate')
    if actual_sr != expected_sr:
        raise SystemExit(f"[Abort] 하이드로폰 샘플링이 {actual_sr} Hz 입니다 (기대값 {expected_sr} Hz). "
                         f"로봇은 움직이지 않았습니다. 장치의 파형 설정을 확인하세요.")
    print(f"[Audio] Sample rate OK: {actual_sr} Hz")
    return actual_sr

# -----------------------------------------------------------
# 설정 및 클래스 정의
# -----------------------------------------------------------    
@dataclass
class ExperimentConfig:
    experiment_name: str = "Audio_Sync_Test"
    robot_ip: str = "172.16.0.2"
    hydrophone_ip: str = "169.254.137.19" # 하이드로폰 IP 확인 필요
    
    target_velocities: float = None
    ready_q: tuple = (-0.0567, -0.0665, 0.0532, -1.3806, 0.0038, 1.3141, -0.0028)
    impact_q: tuple = (-0.0579, -0.1944, 0.0533, -2.0455, 0.0105, 1.8513, -0.0086)

    # ready_pos = np.array([0.45, 0.0, 0.5])
    impact_pos = np.array([0.5, 0.0, 0.3]) # 0.35
    # 충돌 x 위치 무작위 오프셋 범위 [m] (impact_pos[0] 기준). 세 재질 모두 동일하게 사용.
    impact_x_range: tuple = (-0.07, 0.05)
    
    # 임계값 파라미터
    force_base: float = 2.5         # 금속 4.0 ? 2.5
    grad_slope: float = 130.0       # 금속 110.0 흙 105

    # 블록 메타데이터 (config.json에 함께 기록)
    block: str = ""                 # 예: blk01
    material: str = ""              # big_rock | gravel | sandy (그 외는 extra/ 아래 저장)
    box_id: str = ""                # 예: box_R
    note: str = ""
    data_root: str = ""             # 비우면 <frankaTest 상위>/data_new

    # 하이드로폰 샘플링 주파수 기대값 [Hz]. 실제 값이 다르면 시작하지 않는다 (0 이면 검사 안 함).
    audio_sample_rate: int = 128000

    # 1번 조인트를 정면 대비 왼쪽(+y 쪽)으로 돌린 각도 [deg]. 0 이면 1차 실험 자세.
    # ready_q/impact_q/impact_pos/impact_x_range 값은 그대로 두고 실행 시에만 돌려서 쓴다.
    base_yaw_deg: float = 0.0
    # True 면 시작 시 1번 조인트 위치 검사를 건너뛴다 (팔이 크게 돌아가도 되는 것을 확인했을 때만)
    skip_pose_check: bool = False

    # 실행 모드: "impact"(기본, 1차 실험과 동일) | "nocontact"(무접촉 하강-후퇴)
    mode: str = "impact"
    stop_z: float = None            # nocontact 모드의 최저 높이 [m] (지면 높이 z_s + 0.05)
    min_z: float = None             # impact 모드의 하강 깊이 제한 [m]. 감지 없이 여기까지 내려오면 후퇴 (None: 끔)
    # 사이클이 끝난 뒤 녹음을 멈추기 전까지 기다리는 시간 [s]. 1.0 = 1차 실험과 동일.
    # 스트림이 1~3 s 밀리면 그만큼 파일 끝이 잘리므로, 늘리면 충돌 뒤 구간이 잘리는 일을 줄일 수 있다.
    post_wait_s: float = 1.0
    # 한 번의 실행에서 허용할 최대 시도 횟수 (None: 제한 없음 = 1차 실험과 동일).
    # 감지가 안 되는 바닥에서 실패가 끝없이 반복되는 것을 막는다.
    max_attempts: int = None

class ExperimentRunner:
    def __init__(self, config: ExperimentConfig):
        self.cfg = config
        self.striker = None
        self.recorder = None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if not self.cfg.data_root:
            self.cfg.data_root = default_data_root()
        # <data_root>/<material>/<timestamp>_<name>/ (그 아래 구조는 1차 실험과 동일)
        subdir = "nocontact" if self.cfg.mode == "nocontact" else material_subdir(self.cfg.material)
        self.base_dir = os.path.join(self.cfg.data_root, subdir,
                                     f"{timestamp}_{self.cfg.experiment_name}")
        # self.save_dir = os.path.join(project_root, 'data', f"{timestamp}_{self.cfg.experiment_name}")
        # os.makedirs(self.save_dir, exist_ok=True)
        self.dirs = {
            "audio": os.path.join(self.base_dir, "audio"),
            "robot": os.path.join(self.base_dir, "robot_raw"),
            "meta": self.base_dir
        }
        for d in self.dirs.values():
            os.makedirs(d, exist_ok=True)
        
        self.log_file_path = os.path.join(self.base_dir, "event_timestamps.txt")
        
        cfg_dict = asdict(self.cfg)
        cfg_dict['impact_pos'] = [float(p) for p in self.cfg.impact_pos]  # dataclass 필드가 아니라 따로 기록
        # 실제 로봇 베이스 좌표계에서의 값 (base_yaw_deg 적용 후)
        cfg_dict['impact_pos_base'] = [round(float(p), 6) for p in rotate_about_base_z(self.cfg.impact_pos, self.cfg.base_yaw_deg)]
        cfg_dict['ready_q_base'] = [round(float(q), 6) for q in yawed_q(self.cfg.ready_q, self.cfg.base_yaw_deg)]
        with open(os.path.join(self.base_dir, 'config.json'), 'w') as f:
            json.dump(cfg_dict, f, indent=4)

    def setup_system(self):
        print(f"[Conn] Connecting Robot...")
        self.striker = ImpactAwareStriker(self.cfg.robot_ip)
        self.striker.set_base_yaw(self.cfg.base_yaw_deg)
        self.initial_q = self.striker.robot.read_once().q
        try:
            if not self.cfg.skip_pose_check:
                check_joint1_start(self.initial_q, yawed_q(self.cfg.ready_q, self.cfg.base_yaw_deg), self.cfg.base_yaw_deg)
        except SystemExit:
            shutil.rmtree(self.base_dir, ignore_errors=True)  # 방금 만든 빈 실험 폴더는 남기지 않는다
            raise
        
        print(f"[Conn] Connecting Hydrophone...")
        self.recorder = AcousticSessionRecorder(self.cfg.hydrophone_ip, output_dir=self.base_dir)
        try:
            probe_audio_sample_rate(self.recorder, self.cfg.audio_sample_rate)
        except SystemExit:
            shutil.rmtree(self.base_dir, ignore_errors=True)  # 방금 만든 빈 실험 폴더는 남기지 않는다
            raise

    def find_precise_impact_time(self, data_array, f_th, g_th):
        """
        수집된 데이터 배열에서 조건(Force > f_th AND Grad > g_th)을 
        만족하는 첫 번째 순간을 찾습니다.
        """
        if len(data_array) < 2:
            return None, 0.0

        times = data_array[:, 0]
        forces = data_array[:, 1] # Z축 외력 (부호 포함)
        
        # 1. 미분(Gradient) 계산: dF / dt
        # dt가 0일 경우 방지
        dt = np.diff(times)
        dt[dt == 0] = 1e-9 
        grads = np.abs(np.diff(forces) / dt) # 절대값 기울기

        # 2. 조건 검색
        # Gradient 배열 길이는 원본보다 1 작으므로 index 1부터 시작
        for i in range(len(grads)):
            current_force = abs(forces[i+1])
            current_grad = grads[i]

            # [조건] 단순 외력값과 변화율이 설정값을 넘는 순간
            if current_force > f_th and current_grad > g_th:
                return times[i+1], current_force
        
        return None, 0.0

    def _log_failure(self, attempt, v, f_th, g_th, reason):
        """실패한 시도를 성공 행과 같은 열 형식으로 기록한다 (Success_Flag=0, 파일명은 빈 값)."""
        line = f"{attempt},{abs(v):.4f},{f_th:.2f},{g_th:.2f},,,,,,,0,{reason}\n"
        with open(self.log_file_path, "a") as f:
            f.write(line)

    def _save_failure_detail(self, attempt, v, reason, stats=None, raw_data=None, error=None):
        """실패한 시도의 진단 자료를 <실험 폴더>/failed/ 에 남긴다. 실험 동작과 기존 파일에는 영향이 없다.

        failures.log 에 한 줄(시각, 시도 번호, 사유, 예외 내용)을 쓰고, 로봇 데이터가 있으면
        attempt_XXXX.npy 로 저장한다. 여기서 생긴 오류는 경고만 출력하고 넘어간다."""
        try:
            fail_dir = os.path.join(self.base_dir, "failed")
            os.makedirs(fail_dir, exist_ok=True)
            stats = stats or {}
            npy_name = ""
            if raw_data is not None and len(raw_data) > 0:
                npy_name = f"attempt_{attempt:04d}.npy"
                np.save(os.path.join(fail_dir, npy_name), np.array(raw_data))
            err = error if error is not None else stats.get('error')
            err = " ".join(str(err).split()) if err else ""
            fields = [
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"), f"attempt={attempt}", f"v={abs(v):.4f}", f"reason={reason}",
                f"robot_file={npy_name}", f"impact_z={stats.get('impact_z', '')}", f"peak_force={stats.get('peak_force', '')}",
                f"baseline_fz={stats.get('baseline_fz', '')}", f"error={err}",
            ]
            with open(os.path.join(fail_dir, "failures.log"), "a") as f:
                f.write("\t".join(fields) + "\n")
        except Exception as e:
            print(f"[WARN] 실패 진단 자료를 저장하지 못했습니다: {e}")

    def run(self, target_success_count: int):
        print(f"\n[Start] Experiment Loop (Target Success: {target_success_count})")

        header = (
            "Iter,Velocity,Thresh_F,Thresh_G,"
            "Audio_File,Robot_File,Sample_Rate,"
            "Peak_Force,Stiffness_Approx,Impact_Z,Success_Flag,Fail_Reason\n"
        )
        with open(self.log_file_path, "w") as f:
            f.write(header)

        success_count = 0
        attempt_count = 0
        aborted = False
        abort_reason = ""
        curr_impact_pos = self.cfg.impact_pos.copy()
        curr_impact_x = curr_impact_pos[0]
        
        # 임계값은 한 번의 실행 동안 고정 (공식은 1차 실험과 동일)
        v = self.cfg.target_velocities if self.cfg.target_velocities else -0.1
        f_th = self.cfg.force_base + (abs(v)/0.05 - 1.0)*2.0
        g_th = self.cfg.grad_slope * (abs(v)/0.05)

        self.striker.joint_move(yawed_q(self.cfg.ready_q, self.cfg.base_yaw_deg))
        
        while success_count < target_success_count:
            if self.cfg.max_attempts and attempt_count >= self.cfg.max_attempts:
                aborted = True
                abort_reason = "max_attempts"
                break
            attempt_count += 1
            print(f"\n--- Attempt {attempt_count} (Success: {success_count}/{target_success_count}) ---")

            temp_wav_path = self.recorder.start(session_name="temp_recording")
            # [핵심] 오디오 스트림이 실제로 살아서 데이터를 뱉을 때까지 로봇 대기
            if not self.recorder.wait_for_first_packet(timeout=3.0):
                print("⚠️ Audio Init Failed (Timeout). Restarting cycle...")
                self.recorder.stop()
                self._log_failure(attempt_count, v, f_th, g_th, "audio_init_timeout")
                continue # 이번 루프 스킵하고 다시 시작
            
            try:
                time.sleep(2.0) # 물리적 안정화 시간
                curr_impact_pos[0] = curr_impact_x + np.random.uniform(*self.cfg.impact_x_range)
                target_pos = rotate_about_base_z(curr_impact_pos, self.cfg.base_yaw_deg)
                print(f"[Info] Moving to Impact Position: {target_pos[0]:.3f}, {target_pos[1]:.3f}, {target_pos[2]:.3f}")
                
                self.striker.move_to_ready(target_pos)
                time.sleep(2.0) # 물리적 안정화 시간

                if self.cfg.mode == "nocontact":
                    raw_data, stats, isValid = self.striker.execute_nocontact_cycle(v, self.cfg.stop_z, f_threshold=f_th, f_grad_limit=g_th)
                else:
                    raw_data, stats, isValid = self.striker.execute_nudge_cycle(v, f_threshold=f_th, f_grad_limit=g_th, min_z=self.cfg.min_z)

                time.sleep(self.cfg.post_wait_s)
                self.recorder.stop()

                if isValid:
                    if os.path.exists(temp_wav_path):
                        filename_base = f"iter_{success_count:04d}"

                        final_audio_path = os.path.join(self.dirs["audio"], f"{filename_base}.wav")
                        shutil.move(str(temp_wav_path), final_audio_path) # temp 파일을 최종 경로로 이동
                        
                        # 데이터 처리 및 로깅 
                        raw_data_array = np.array(raw_data)
                        final_robot_path = os.path.join(self.dirs["robot"], f"{filename_base}.npy")
                        # os.makedirs(os.path.dirname(raw_save_path), exist_ok=True)
                        np.save(final_robot_path, raw_data_array)
                        
                        sr = self.recorder.meta.get('sample_rate', 0) or 0
                        stiffness = stats['peak_force'] / stats['penetration_depth'] if stats['penetration_depth'] > 0.001 else 9999.0

                        log_line = (
                            f"{attempt_count},{abs(v):.4f},{f_th:.2f},{g_th:.2f},"
                            f"{os.path.basename(final_audio_path)},{os.path.basename(final_robot_path)},{sr},"
                            f"{stats['peak_force']:.2f},{stiffness:.2f},{stats['impact_z']:.4f},1,\n"
                        )
                        
                        with open(self.log_file_path, "a") as f:
                            f.write(log_line)

                        success_count += 1
                        print(f"SUCCESS! -> Total Success: {success_count}")
                    else:
                        print(f"FAILED: Audio file not found after recording.")
                        self._log_failure(attempt_count, v, f_th, g_th, "audio_missing")
                else:
                    if stats.get('unexpected_contact'):
                        reason = "unexpected_contact"
                    elif stats.get('baseline_exceeded'):
                        reason = "baseline_force"
                    elif stats.get('depth_limit'):
                        reason = "depth_limit"
                    else:
                        reason = "invalid_strike"
                    print(f"FAILED: Invalid Strike during internal logic. ({reason})")
                    if os.path.exists(temp_wav_path):
                        os.remove(temp_wav_path)
                    self._log_failure(attempt_count, v, f_th, g_th, reason)
                    self._save_failure_detail(attempt_count, v, reason, stats=stats, raw_data=raw_data)
                    if reason in ("unexpected_contact", "baseline_force"):
                        # [안전] 무접촉이어야 하는데 닿았다 -> stop_z 가 틀렸을 수 있으므로 반복하지 않는다
                        # 기준 힘이 임계값 이상이다 -> 다시 해도 같으므로 반복하지 않는다
                        abort_reason = reason
                        aborted = True
                        break

            except Exception as e:
                # [중요] Reflex 등 libfranka 에러 발생 시 여기서 Catch
                print(f"ERROR during attempt {attempt_count}: {e}")
                print("Recovering robot state...")
                
                self.recorder.stop() # 에러 나도 녹음은 꺼야 함
                if temp_wav_path and os.path.exists(temp_wav_path):
                    os.remove(temp_wav_path)
                self._log_failure(attempt_count, v, f_th, g_th, f"exception:{type(e).__name__}")
                self._save_failure_detail(attempt_count, v, f"exception:{type(e).__name__}", error=f"{type(e).__name__}: {e}")

                self.striker.recover() # 에러 복구 및 정지 해제
                time.sleep(2.0) # 복구 후 대기
                continue # 다음 attempt로 자동 진행

        if aborted and abort_reason == "max_attempts":
            print(f"\n[Stop] 시도 {attempt_count}회(--max_attempts)에 도달해 멈춥니다: 성공 {success_count}/{target_success_count}. "
                  f"실패 사유는 {os.path.basename(self.log_file_path)} 와 failed/ 를 확인하세요.")
        elif aborted and abort_reason == "baseline_force":
            print(f"\n[Abort] 접촉 전 기준 힘이 임계값 이상입니다 (attempt {attempt_count}). "
                  f"엔드이펙터 질량 설정과 실제 장착물을 확인하세요.")
        elif aborted:
            print(f"\n[Abort] Unexpected contact in no-contact mode at attempt {attempt_count}. "
                  f"stop_z({self.cfg.stop_z}) 와 지면 높이를 다시 확인하세요.")
        else:
            print(f"\n[Done] Target dataset reached: {success_count} samples "
                  f"({attempt_count} attempts, {attempt_count - success_count} failed).")
        self.cleanup()
        self.abort_reason = abort_reason if aborted else ""
        return not aborted
    
    def cleanup(self):
        if self.striker:
            self.striker.joint_move(self.initial_q)
        print(f"[Done] Log saved: {self.log_file_path}")

# -----------------------------------------------------------
# 지면 높이 측정 (오디오 녹음 없음)
# -----------------------------------------------------------
SURFACE_XS = (0.44, 0.50, 0.55)   # 측정 x 지점 [m], y = 0
SURFACE_VEL = -0.05               # 측정 하강 속도 [m/s]

def force_onset_height(raw_data, dev_n=2.5):
    """
    지면 측정 한 지점의 로봇 데이터에서 '힘이 붙기 시작한 높이'를 추정한다 (참고용, 감지 조건과 무관).

    하강 초반(시작 높이보다 2~10 cm 아래) 구간의 Fz 중앙값을 기준으로 삼고, 그 구간 뒤에서 Fz 가 기준에서
    dev_n [N] 넘게 벗어난 채로 hold 행(20 ms) 동안 유지되는 첫 지점의 z 를 돌려준다. 무른 모래처럼 힘 변화율
    조건을 못 넘겨 감지가 안 되는 바닥에서도 표면 높이를 가늠할 수 있다. 구할 수 없으면 None.
    반환: (z_onset, 기준 Fz, 최저점 z, 최대 |Fz|) 또는 None
    """
    hold = 20
    a = np.asarray(raw_data)
    if a.ndim != 2 or a.shape[0] < 300 or a.shape[1] < 7:
        return None
    z, fz = a[:, 3], a[:, 6]
    i_low = int(np.argmin(z))
    ref_rows = np.where((z[:i_low] < z[0] - 0.02) & (z[:i_low] > z[0] - 0.10))[0]
    if len(ref_rows) < 100:
        return None
    ref = float(np.median(fz[ref_rows]))
    over = np.abs(fz - ref) > dev_n
    for j in range(int(ref_rows[-1]) + 1, i_low + 1):
        if over[j:j + hold].all() and len(over[j:j + hold]) == hold:
            return float(z[j]), ref, float(z[i_low]), float(np.abs(fz).max())
    return None     # 최저점까지 힘이 붙지 않았다


def measure_surface(config: ExperimentConfig, xs=SURFACE_XS, vel=SURFACE_VEL):
    """
    각 x 지점에서 vel 로 하강해 충돌이 감지된 z(stats['impact_z'])를 읽고, 누름 없이 바로 후퇴한다.
    x 는 1차 실험 기준 좌표이며, base_yaw_deg 가 있으면 실제 위치는 베이스 z축으로 그만큼 돌린 곳이다.
    결과는 <data_root>/surface_log.csv 에 datetime, block, material, x, z_s 로 추가한다.
    측정에 성공한 z_s 목록을 반환한다.
    """
    data_root = config.data_root or default_data_root()
    os.makedirs(data_root, exist_ok=True)
    log_path = os.path.join(data_root, "surface_log.csv")
    if not os.path.exists(log_path):
        with open(log_path, "w") as f:
            f.write("datetime,block,material,x,z_s\n")

    # 임계값 공식은 충돌 실험과 동일
    f_th = config.force_base + (abs(vel)/0.05 - 1.0)*2.0
    g_th = config.grad_slope * (abs(vel)/0.05)

    print(f"[Conn] Connecting Robot...")
    striker = ImpactAwareStriker(config.robot_ip)
    striker.set_base_yaw(config.base_yaw_deg)
    initial_q = striker.robot.read_once().q
    ready_q = yawed_q(config.ready_q, config.base_yaw_deg)
    if not config.skip_pose_check:
        check_joint1_start(initial_q, ready_q, config.base_yaw_deg)
    striker.joint_move(ready_q)

    # 각 지점의 로봇 데이터를 남긴다 (감지 실패 원인 확인용. surface_log.csv 형식은 그대로)
    raw_dir = os.path.join(data_root, "surface_raw")
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    onset_list = []

    z_list = []
    for x in xs:
        pos = config.impact_pos.copy()
        pos[0], pos[1] = x, 0.0
        pos = rotate_about_base_z(pos, config.base_yaw_deg)
        print(f"\n--- Surface point x = {x:.3f} (base: {pos[0]:.3f}, {pos[1]:.3f}) ---")
        try:
            striker.move_to_ready(pos)
            time.sleep(2.0) # 물리적 안정화 시간
            raw_data, stats, is_valid = striker.execute_nudge_cycle(vel, f_threshold=f_th, f_grad_limit=g_th, press=False,
                                                                 min_z=config.min_z)
            time.sleep(1.0)
        except Exception as e:
            print(f"ERROR at x = {x:.3f}: {e}")
            striker.recover()
            time.sleep(2.0)
            continue

        try:
            if raw_data is not None and len(raw_data) > 0:
                os.makedirs(raw_dir, exist_ok=True)
                np.save(os.path.join(raw_dir, f"{run_tag}_{config.block}_x{x:.3f}.npy"), np.array(raw_data))
                onset = force_onset_height(raw_data)
                if onset is not None:
                    onset_list.append(onset[0])
                    print(f"[참고] 힘이 붙기 시작한 높이 z = {onset[0]:.4f} m "
                          f"(하강 중 Fz {onset[1]:+.1f} N 에서 2.5 N 벗어난 곳), 최저점 {onset[2]:.4f} m, 최대 |Fz| {onset[3]:.1f} N")
        except Exception as e:
            print(f"[WARN] 지면 측정 로봇 데이터를 저장하지 못했습니다: {e}")

        if stats.get('baseline_exceeded'):
            print(f"[Abort] 접촉 전 기준 힘이 임계값 {f_th:.2f} N 이상이라 지면 측정을 중단합니다.")
            break

        if stats.get('depth_limit'):
            print(f"FAILED: x = {x:.3f} 에서 min_z {config.min_z} m 까지 감지되지 않았습니다 (무른 바닥이거나 빈 자리).")
            continue

        if not is_valid:
            print(f"FAILED: no valid surface detection at x = {x:.3f}")
            continue

        z_s = stats['impact_z']
        z_list.append(z_s)
        with open(log_path, "a") as f:
            f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')},{config.block},{config.material},{x:.3f},{z_s:.4f}\n")
        print(f"z_s = {z_s:.4f} m")

    striker.joint_move(initial_q)

    print(f"\n[Surface] {len(z_list)}/{len(xs)} points measured -> {log_path}")
    if z_list:
        print(f"[Surface] z_s mean = {np.mean(z_list):.4f} m (min {np.min(z_list):.4f}, max {np.max(z_list):.4f})")
    if onset_list:
        print(f"[Surface] 참고: 힘이 붙기 시작한 높이 평균 = {np.mean(onset_list):.4f} m ({len(onset_list)} 지점, "
              f"min {np.min(onset_list):.4f}, max {np.max(onset_list):.4f}). 로봇 데이터: {raw_dir}")
    return z_list

# -----------------------------------------------------------
# 대기 자세로 이동 (녹음·기록 없음)
# -----------------------------------------------------------
def park(config: ExperimentConfig):
    """
    준비 자세(ready_q 를 base_yaw_deg 만큼 돌린 자세)로 관절 이동하고 그대로 끝낸다.
    각 실행은 끝날 때 '시작했던 자세'로 돌아가므로, 박스를 바꾸기 전이나 실행을
    Ctrl+C 로 멈춘 뒤에 이 명령으로 팔을 올려 두면 이후 실행도 준비 자세에서 시작하고 끝난다.
    """
    print(f"[Conn] Connecting Robot...")
    striker = ImpactAwareStriker(config.robot_ip)
    striker.set_base_yaw(config.base_yaw_deg)
    state = striker.robot.read_once()
    ready_q = yawed_q(config.ready_q, config.base_yaw_deg)
    if not config.skip_pose_check:
        check_joint1_start(state.q, ready_q, config.base_yaw_deg)
    print(f"[Park] 현재 EE: x {state.O_T_EE[12]:.3f}, y {state.O_T_EE[13]:.3f}, z {state.O_T_EE[14]:.3f} m")
    striker.joint_move(ready_q)
    state = striker.robot.read_once()
    print(f"[Park] 준비 자세 도착. EE: x {state.O_T_EE[12]:.3f}, y {state.O_T_EE[13]:.3f}, z {state.O_T_EE[14]:.3f} m"
          f" | Fz {state.O_F_ext_hat_K[2]:+.2f} N")

# -----------------------------------------------------------
# 배경음 녹음 (로봇은 연결하지도 움직이지도 않음)
# -----------------------------------------------------------
def record_background(config: ExperimentConfig, seconds: float):
    """
    하이드로폰만 seconds 초 동안 녹음해
    <data_root>/background/<block>_<material>_bg_<timestamp>.wav 로 저장한다.
    저장한 파일 경로를 반환하고, 실패하면 None 을 반환한다.
    """
    import wave

    data_root = config.data_root or default_data_root()
    bg_dir = os.path.join(data_root, "background")

    print(f"[Conn] Connecting Hydrophone...")
    recorder = AcousticSessionRecorder(config.hydrophone_ip, output_dir=bg_dir)

    temp_wav_path = recorder.start(session_name=f"{config.block}_{config.material}_bg")
    final_path = None
    got_packet = recorder.wait_for_first_packet(timeout=5.0)
    actual_sr = recorder.meta.get('sample_rate')
    if got_packet and config.audio_sample_rate and actual_sr != config.audio_sample_rate:
        print(f"⚠️ 하이드로폰 샘플링이 {actual_sr} Hz 입니다 (기대값 {config.audio_sample_rate} Hz). 장치의 파형 설정을 확인하세요.")
        recorder.stop()
        if temp_wav_path and os.path.exists(temp_wav_path):
            os.remove(temp_wav_path)
    elif got_packet:
        print(f"[Background] Recording {seconds:.1f} s ...")
        time.sleep(seconds)
        recorder.stop()
        if temp_wav_path and os.path.exists(temp_wav_path):
            final_path = os.path.join(bg_dir, os.path.basename(temp_wav_path))
            shutil.move(str(temp_wav_path), final_path)
    else:
        print("⚠️ Audio Init Failed (Timeout).")
        recorder.stop()

    # 녹음기가 만든 임시 폴더(audio_wavs)는 비어 있으면 지운다
    try:
        os.rmdir(str(recorder.output_dir))
    except OSError:
        pass

    if final_path is None:
        print("[Background] FAILED: no audio file was saved.")
        return None

    with wave.open(final_path, 'rb') as wf:
        sr, n = wf.getframerate(), wf.getnframes()
    print(f"[Background] Saved: {final_path} ({n / sr:.1f} s, {sr} Hz)")
    return final_path
