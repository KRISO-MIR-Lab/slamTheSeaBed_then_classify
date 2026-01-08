import os
import sys
import time
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dataclasses import dataclass, asdict
from datetime import datetime
import threading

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
# 설정 및 클래스 정의
# -----------------------------------------------------------    
@dataclass
class ExperimentConfig:
    experiment_name: str = "Audio_Sync_Test"
    robot_ip: str = "172.16.0.2"
    hydrophone_ip: str = "169.254.137.19" # 하이드로폰 IP 확인 필요
    
    target_velocities: list = None
    ready_q: tuple = (-0.0567, -0.0665, 0.0532, -1.3806, 0.0038, 1.3141, -0.0028)
    impact_q: tuple = (-0.0579, -0.1944, 0.0533, -2.0455, 0.0105, 1.8513, -0.0086)

    ready_pos = np.array([0.45, 0.0, 0.5])
    impact_pos = np.array([0.45, 0.0, 0.3])
    
    # 임계값 파라미터
    force_base: float = 4.0         # 금속 4.0
    grad_slope: float = 300.0       # 금속 300.0 흙 105

class ExperimentRunner:
    def __init__(self, config: ExperimentConfig):
        self.cfg = config
        self.striker = None
        self.recorder = None
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.save_dir = os.path.join(project_root, 'data', f"{timestamp}_{self.cfg.experiment_name}")
        os.makedirs(self.save_dir, exist_ok=True)
        
        self.log_file_path = os.path.join(self.save_dir, "event_timestamps.txt")
        
        with open(os.path.join(self.save_dir, 'config.json'), 'w') as f:
            json.dump(asdict(self.cfg), f, indent=4)

    def setup_system(self):
        print(f"[Conn] Connecting Robot...")
        self.striker = ImpactAwareStriker(self.cfg.robot_ip)
        self.initial_q = self.striker.robot.read_once().q
        
        print(f"[Conn] Connecting Hydrophone...")
        self.recorder = AcousticSessionRecorder(self.cfg.hydrophone_ip, output_dir=self.save_dir)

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

    def run(self):
        print(f"\n[Start] Experiment Loop")
        
        # [핵심 변경 1] 오디오 시작 직전/직후 시간을 기준점(T0)으로 설정
        self.audio_start_time = time.time()
        wav_path = self.recorder.start(session_name="exp_session")
        wav_filename = os.path.basename(wav_path)
        
        print(f"[Sync] Audio Start Time (Abs): {self.audio_start_time:.6f}")

        # Sample_Rate: 오디오 인덱싱 필수 정보
        # Geometry: Impact_X, Y, Z
        # Physics: Pen_Depth (침투 깊이), Contact_Dur (접촉 시간)
        # Stability: Force_XY (미끄러짐), Eff_Mass (동역학)
        header = (
            "Iter,Velocity,Thresh_F,Thresh_G,"
            "Impact_Time_Audio_Rel,Impact_Force,Wav_Filename,Sample_Rate,"
            "Impact_X,Impact_Y,Impact_Z,"
            "Pen_Depth,Contact_Dur,Peak_Force_XY,Eff_Mass\n"
        )
        
        with open(self.log_file_path, "w") as f:
            f.write(header)

        print(f"{'Iter':>4} | {'Vel':>6} | {'Limit(F)':>8} | {'Impact(Rel)':>12}")
        print("-" * 60)

        last_impact_x = self.cfg.ready_pos[0]

        try:
            curr_impact_pos = self.cfg.impact_pos.copy()

            # self.striker.joint_move(self.cfg.ready_q)
            self.striker.move_to_ready(self.cfg.ready_pos)
            
            for i, v in enumerate(self.cfg.target_velocities):
                
                curr_impact_pos[0] = last_impact_x
                # print(curr_impact_pos)

                # self.striker.joint_move(self.cfg.impact_q)
                self.striker.move_to_ready(curr_impact_pos)
                
                time.sleep(2.0)
                
                f_th = self.cfg.force_base + (abs(v)/0.05 - 1.0)*2.0
                g_th = self.cfg.grad_slope * (abs(v)/0.05)

                # [실행] raw_data는 절대 시간을 포함함
                # raw_data, stats, isValid = self.striker.execute_strike_cycle(v, f_threshold=f_th, f_grad_limit=g_th)
                raw_data, stats, isValid = self.striker.execute_nudge_cycle(v, f_threshold=f_th, f_grad_limit=g_th)

                if isValid:
                    # [분석] 절대 시간 기반 충돌 시점 탐색
                    impact_abs_time, impact_force = self.find_precise_impact_time(raw_data, f_th, g_th)
                    
                    if impact_abs_time is None:
                        rel_time = -777
                    else:
                        # [핵심 변경 2] 절대 시간 - 오디오 시작 시간 = 오디오 기준 상대 시간
                        rel_time = impact_abs_time - self.audio_start_time
                        # rel_time = f"{rel_time:.6f}"

                    sr = self.recorder.meta.get('sample_rate', 0)
                    if sr is None: sr = 0

                    # 3. CSV 기록
                    log_line = (
                        f"{i},{abs(v):.4f},{f_th:.2f},{g_th:.2f},"
                        f"{rel_time:.6f},{impact_force:.2f},{wav_filename},{sr},"
                        f"{stats['impact_x']:.4f},{stats['impact_y']:.4f},{stats['impact_z']:.4f},"
                        f"{stats['penetration_depth']:.6f},"   # .5f -> .6f (더 정밀하게)
                        f"{stats['contact_duration']:.6f},"    # .4f -> .6f (ms 단위 분석 필요)
                        f"{stats['peak_force_xy']:.4f},"       # .2f -> .4f (0.00 문제 해결)
                        f"{stats['eff_mass']:.3f}\n"
                    )
                    
                    with open(self.log_file_path, "a") as f:
                        f.write(log_line)

                    print(f"{i:>4} | {abs(v):>6.2f} | {f_th:>6.1f} | {rel_time:>8.3f} | {stats['penetration_depth']:>8.4f} | {stats['peak_force_xy']:>8.2f}")
                else:
                    print(f"{i:>4} | {abs(v):>6.2f} | {'Invalid Strike':>20}")
                
                if last_impact_x > 0.7: last_impact_x = 0.45
                else: 
                    # last_impact_x += 0.05
                    last_impact_x += 0.00

                time.sleep(2.0)

        except KeyboardInterrupt:
            print("\n[Stop] Interrupted.")
        finally:
            self.cleanup()

    def cleanup(self):
        if self.striker:
            self.striker.joint_move(self.initial_q)
        if self.recorder:
            self.recorder.stop()
        print(f"[Done] Log saved: {self.log_file_path}")

def main():
    # velocities = [-0.05, -0.10, -0.15, -0.20, -0.25]
    velocities = [-0.05] * 2
    config = ExperimentConfig(target_velocities=velocities)
    runner = ExperimentRunner(config)
    runner.setup_system()
    runner.run()

if __name__ == "__main__":
    main()