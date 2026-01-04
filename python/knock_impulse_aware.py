import numpy as np
import time
import argparse
import os

from pylibfranka import Robot, CartesianVelocities, ControllerMode, CartesianPose
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from example_common import MotionGenerator, setDefaultBehaviour

class JerkLimiter:
    """
    S-Curve 속도 프로파일 생성을 위한 Jerk 제한 클래스
    가속도의 급격한 변화(Infinite Jerk)를 막아 로봇의 Reflex Error를 방지합니다.
    """
    def __init__(self, max_accel, max_jerk, dt=0.001):
        self.max_accel = max_accel
        self.max_jerk = max_jerk
        self.current_accel = 0.0
        self.dt = dt

    def update(self, v_current, v_target):
        # 1. 목표 가속도 계산
        req_accel = (v_target - v_current) / self.dt

        # 2. 가속도 클리핑 (Max Acceleration)
        req_accel = np.clip(req_accel, -self.max_accel, self.max_accel)

        # 3. 저크 클리핑 (Max Jerk: 가속도의 변화율 제한)
        d_accel = req_accel - self.current_accel
        max_d_accel = self.max_jerk * self.dt
        d_accel = np.clip(d_accel, -max_d_accel, max_d_accel)

        # 4. 현재 가속도 및 속도 업데이트
        self.current_accel += d_accel
        v_next = v_current + self.current_accel * self.dt

        return v_next, self.current_accel

class ImpactAwareStriker:
    def __init__(self, robot_ip, restitution=0.8):
        self.robot = Robot(robot_ip)
        self.robot.automatic_error_recovery()

        # 로봇 모델 로드 (Mass Matrix, Jacobian 계산용)
        try:
            self.model = self.robot.load_model()
            self.has_model = True
        except Exception as e:
            print(f"[WARN] 모델 로드 실패: {e}. 유효 질량 계산 기능이 비활성화됩니다.")
            self.has_model = False

        # 파라미터 설정
        self.RESTITUTION_COEFF = restitution  # 반발 계수 (0.0~1.0, 높을수록 빠르게 후퇴)

        # 충격 감지 임계값
        self.F_THRESHOLD = 4.0      # N
        self.F_GRAD_LIMIT = 300.0   # N/s

        # 안전 제한 (가속도 상향 조정 가능)
        self.MAX_ACCEL = 5.0        # m/s^2 (기존 1.5 한계 돌파)
        self.MAX_JERK = 1000.0      # m/s^3

        self.TARGET_READY_POS = np.array([0.4, -0.2, 0.3])
        self.TARGET_QUAT = R.from_euler('xyz', [np.pi, 0, 0])

    def get_effective_mass_z(self, state):
        """
        Z축 방향의 Operational Space Effective Mass(유효 질량) 계산
        Lambda = (J * M^-1 * J^T)^-1
        """
        if not self.has_model:
            return 1.0 # Default fallback

        # 1. Mass Matrix (7x7)
        M = np.array(self.model.mass(state)).reshape((7, 7), order='F')

        # 2. Jacobian (6x7) - EE frame
        # (pylibfranka의 버전에 따라 메서드명이 다를 수 있음, 예: zero_jacobian)
        J = np.array(self.model.zero_jacobian(state)).reshape((6, 7), order='F')

        # 3. Z축(2번 인덱스) 관련 유효 질량 계산
        try:
            M_inv = np.linalg.inv(M)
            Lambda_inv = J @ M_inv @ J.T
            # Z축 방향의 관성만 추출 (Lambda_inv의 (2,2) 요소의 역수 근사)
            # 정확한 풀 식: Lambda = inv(Lambda_inv), 그 중 [2,2]
            Lambda = np.linalg.inv(Lambda_inv)
            m_eff = Lambda[2, 2]
            return m_eff
        except np.linalg.LinAlgError:
            return 1.0

    def recover(self):
        self.robot.stop()
        time.sleep(0.2)
        self.robot.automatic_error_recovery()

    def move_to_ready(self, duration=2.5):
        print("Phase 1: 준비 자세로 이동 중...")
        self.robot.set_collision_behavior([50.0]*7, [50.0]*7, [50.0]*6, [50.0]*6)

        # [최적화 1] 제어 시작 전 현재 상태 미리 읽기
        initial_state = self.robot.read_once()
        start_matrix = np.array(initial_state.O_T_EE).reshape((4, 4), order='F')
        start_pos = start_matrix[:3, 3].copy()
        start_quat = R.from_matrix(start_matrix[:3, :3])

        # [최적화 2] 무거운 객체(Slerp)는 루프 밖에서 미리 생성
        slerp = Slerp([0, 1], R.from_quat([start_quat.as_quat(), self.TARGET_QUAT.as_quat()]))

        # [최적화 3] 루프 내 사용할 변수 미리 선언 (Memory Pre-allocation)
        pose_m = np.eye(4)
        time_elapsed = 0.0
        is_first_step = True

        # 제어 시작
        control = self.robot.start_cartesian_pose_control(ControllerMode.JointImpedance)

        try:
            while True:
                state, cycle_duration = control.readOnce()

                # [핵심 수정] 첫 번째 루프에서는 현재 위치를 그대로 명령하여 discontinuity 방지
                if is_first_step:
                    control.writeOnce(CartesianPose(initial_state.O_T_EE))
                    is_first_step = False
                    continue

                time_elapsed += cycle_duration.to_sec()
                t = min(time_elapsed / duration, 1.0)
                s = 10*(t**3) - 15*(t**4) + 6*(t**5)

                curr_pos = start_pos + s * (self.TARGET_READY_POS - start_pos)
                curr_rot = slerp(s).as_matrix()

                # 4x4 행렬 생성 및 전송
                pose_m = np.eye(4)
                pose_m[:3, :3] = curr_rot
                pose_m[:3, 3] = curr_pos
                control.writeOnce(CartesianPose(list(pose_m.flatten('F'))))

                if t >= 1.0:
                    print("목표 포즈 도달 완료.")
                    break
        finally:
            del control
            self.recover()

    def execute_strike_cycle(self, tgt_vel, f_threshold=None, f_grad_limit=None):
        print("\n=== Impact-Aware Strike 시작 ===")

        # 1. 초기 파라미터 안전하게 하향 조정 (테스트 후 점진적 상향 권장)
        # 1.0 / 200.0 에서 성공하면 -> 2.0 / 500.0 -> 3.0 / 800.0 순으로 올리세요.
        SAFE_ACCEL = 3.2  # m/s^2 (처음엔 낮게 시작)
        SAFE_JERK = 1500.0 # m/s^3

        # 1. 임계값 설정 (인자로 받지 않았을 경우 기본값 사용)
        if f_threshold is None:
            f_threshold = self.F_THRESHOLD
        if f_grad_limit is None:
            f_grad_limit = self.F_GRAD_LIMIT

        print(f"Target Vel: {tgt_vel} m/s")
        print(f"Thresholds -> Force: {f_threshold}N, Gradient: {f_grad_limit}N/s")

        # 충돌 동작(Reflex) 둔감화
        self.robot.set_collision_behavior(
            [200.0]*7, [200.0]*7, [200.0]*6, [200.0]*6
        )

        self.robot.set_cartesian_impedance([2000.0, 2000.0, 2000.0, 200.0, 200.0, 200.0])

        control = self.robot.start_cartesian_velocity_control(ControllerMode.CartesianImpedance)

        # 유틸리티 초기화
        jerk_limiter = JerkLimiter(SAFE_ACCEL, SAFE_JERK)

        force_log = []
        current_v_z = 0.0
        prev_f_z = 0.0
        is_impacted = False
        is_retracting = False
        start_retract_pos = 0.0

        target_v_z = 0.0
        retract_v_target = 0.0

        # [수정 2] Warm-up 카운터
        warmup_steps = 50

        try:
            while True:
                state, duration = control.readOnce()
                dt = duration.to_sec()
                if dt == 0: dt = 0.001

            # --- [Warm-up Phase] ---
                # 통신 초기화 및 안정화를 위해 0 명령 전송
                if warmup_steps > 0:
                    control.writeOnce(CartesianVelocities([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
                    warmup_steps -= 1

                    # 센서 초기값 갱신 (튀는 값 방지)
                    prev_f_z = abs(state.O_F_ext_hat_K[2])
                    continue
                # -----------------------

                # Z축 힘 및 위치
                f_z = abs(state.O_F_ext_hat_K[2])
                force_log.append(f_z)
                curr_z = state.O_T_EE[14]
                f_grad = (f_z - prev_f_z) / dt
                prev_f_z = f_z

                # 상태 머신
                if not is_impacted:
                    # [Phase 1: Approach]
                    target_v_z = tgt_vel

                    if (f_z > f_threshold) and (f_grad > f_grad_limit):
                        is_impacted = True
                        is_retracting = True
                        start_retract_pos = curr_z

                        m_eff = self.get_effective_mass_z(state)
                        raw_retract_v = abs(tgt_vel) * self.RESTITUTION_COEFF
                        scale_factor = 1.0 / np.sqrt(max(m_eff, 0.1))
                        retract_v_target = np.clip(raw_retract_v * scale_factor * 2.0, 0.2, 0.8)

                        print(f"!!! IMPACT !!! Force: {f_z:.2f}N, Retract Vel: {retract_v_target:.3f}")

                elif is_retracting:
                    target_v_z = retract_v_target
                    if curr_z > start_retract_pos + 0.05:
                        is_retracting = False
                        target_v_z = 0.0
                else:
                    target_v_z = 0.0
                    if abs(current_v_z) < 0.001:
                        print("동작 완료.")
                        break

                # 속도 프로파일 업데이트
                current_v_z, curr_accel = jerk_limiter.update(current_v_z, target_v_z)

                # 명령 전송
                control.writeOnce(CartesianVelocities([0.0, 0.0, current_v_z, 0.0, 0.0, 0.0]))

        except KeyboardInterrupt:
            print("사용자 중단")
        except Exception as e:
            print(f"에러 발생: {e}")
        finally:
            del control
            self.recover()

            if force_log:
                f_data = np.array(force_log)
                stats = {
                    'peak_force': np.max(f_data),      # 최대값 (기존 max_f_z)
                    'mean_force': np.mean(f_data),     # 평균값
                    'median_force': np.median(f_data), # 중앙값 (노이즈에 강건함)
                    'std_force': np.std(f_data),       # 표준편차 (데이터 흔들림 정도)
                    'min_force': np.min(f_data)        # 최소값 (센서 바이어스 확인용)
                }
            else:
                # 데이터가 없는 예외 상황 대비
                stats = {
                    'peak_force': 0.0, 'mean_force': 0.0,
                    'median_force': 0.0, 'std_force': 0.0, 'min_force': 0.0
                }

            return stats

    def return_to_initial(self, target_q):
        print("\nPhase 3: 초기 관절 자세로 복귀 시작...")
        self.robot.set_collision_behavior([100.0]*7, [100.0]*7, [100.0]*6, [100.0]*6)
        try:
            generator = MotionGenerator(0.2, target_q)
            control = self.robot.start_joint_position_control(ControllerMode.JointImpedance)
            while True:
                state, duration = control.readOnce()
                jp = generator(state, duration.to_sec())
                control.writeOnce(jp)
                if jp.motion_finished: break
        finally:
            del control
            self.robot.stop()

def main():
    os.nice(-20)

    robot_ip = "172.16.0.2"
    vel = -0.05

    striker = ImpactAwareStriker(robot_ip)

    initial_state = striker.robot.read_once()
    initial_q = initial_state.q

    # 관절 제어로 이동 (자코비안 문제 없음)
    striker.move_to_ready()
    result_force = striker.execute_strike_cycle(vel)
    print(result_force)
    striker.return_to_initial(initial_q)

if __name__ == "__main__":
    main()