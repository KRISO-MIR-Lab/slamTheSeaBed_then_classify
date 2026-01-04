import numpy as np
import time
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from example_common import MotionGenerator, setDefaultBehaviour
from pylibfranka import CartesianVelocities, CartesianPose, ControllerMode, Robot
import os

class StrikeManager:
    def __init__(self, robot_ip="172.16.0.2", f_threshold=10.0, f_grad_thres=400.0, accel=1.5):
        self.robot = Robot(robot_ip)
        self.robot.automatic_error_recovery()
        setDefaultBehaviour(self.robot)

        # 제어 파라미터
        self.F_THRESHOLD = f_threshold
        self.ACCEL = accel
        self.V_RETRACT = 0.3
        self.RETRACT_DIST = 0.02
        self.FORCE_GRADIENT_LIMIT = f_grad_thres  # N/s 단위 (dt가 0.001s라면 루프당 0.4N 변화)
        self.TARGET_READY_POS = np.array([0.4, -0.2, 0.3])
        self.TARGET_QUAT = R.from_euler('xyz', [np.pi, 0, 0])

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

    def execute_strike(self, v_impact):
        """특정 속도로 타격 후 Peak Force 반환"""
        self.robot.set_cartesian_impedance([2000.0, 2000.0, 2000.0, 200.0, 200.0, 200.0])
        self.robot.set_collision_behavior(
            [150.0]*7, [150.0]*7,
            [150.0]*6, [150.0]*6
        )

        control = self.robot.start_cartesian_velocity_control(ControllerMode.CartesianImpedance)

        dynamic_retract_v = min(abs(v_impact) * 2.0, 4.0)
        dynamic_retract_v = max(0.3, dynamic_retract_v)

        # dynamic_accel = (abs(v_impact)* 2.0)
        # dynamic_accel = min(dynamic_accel, 1.5)

        is_impacted = False
        current_v_z = 0.0
        max_f_z = 0.0
        prev_f_z = 0.0
        start_retract_z = 0.0
        is_retracting = False
        force_log = []

        try:
            while True:
                state, duration = control.readOnce()
                dt = duration.to_sec()

                if dt == 0: dt = 0.0001

                f_z = abs(state.O_F_ext_hat_K[2])
                force_log.append(f_z)

                curr_z = state.O_T_EE[14]
                f_gradient = (f_z - prev_f_z) / dt
                prev_f_z = f_z  # 다음 루프를 위해 저장

                if f_z > max_f_z: max_f_z = f_z

                if not is_impacted:
                    if (f_gradient > self.FORCE_GRADIENT_LIMIT) and (f_z >= self.F_THRESHOLD):
                        print(f"[IMPACT] Gradient: {f_gradient:.1f} N/s, Force: {f_z:.2f}N")
                        is_impacted = True
                        is_retracting = True
                        start_retract_z = curr_z
                        target_v_z = self.V_RETRACT
                        # target_v_z = dynamic_retract_v
                    else:
                        target_v_z = v_impact
                else:
                    if curr_z >= (start_retract_z + self.RETRACT_DIST):
                        target_v_z = 0.0
                        is_retracting = False
                    else:
                        target_v_z = self.V_RETRACT
                        # target_v_z = dynamic_retract_v

                v_diff = target_v_z - current_v_z
                step_limit = self.ACCEL * dt
                # step_limit = dynamic_accel * dt
                current_v_z += np.clip(v_diff, -step_limit, step_limit)
                control.writeOnce(CartesianVelocities([0, 0, current_v_z, 0, 0, 0]))

                if is_impacted and not is_retracting and abs(current_v_z) < 0.01:
                    break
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
        print("\nPhase 4: 초기 관절 자세로 복귀 시작...")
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
    exp = StrikeManager(f_threshold=5.2, f_grad_thres=700.0, accel=1.5)
    initial_state = exp.robot.read_once()
    initial_q = initial_state.q

    exp.move_to_ready()
    result_force = exp.execute_strike(v_impact=-0.4)
    print(result_force)
    exp.return_to_initial(initial_q)

if __name__ == "__main__":
    main()