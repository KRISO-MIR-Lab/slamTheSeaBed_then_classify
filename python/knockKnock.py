import numpy as np
import time
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
from example_common import MotionGenerator, setDefaultBehaviour
from pylibfranka import CartesianVelocities, CartesianPose, ControllerMode, Robot

def main():
    # 로봇 연결 및 초기화
    robot = Robot("172.16.0.2")
    robot.automatic_error_recovery()
    setDefaultBehaviour(robot)

    # ---------------------------------------------------------
    # 1단계: 초기 상태 저장
    # ---------------------------------------------------------
    initial_state = robot.read_once()
    initial_q = initial_state.q  # 최종 복귀를 위한 관절 값
    target_q = initial_q.copy()

    cartesian_control = robot.start_cartesian_pose_control(ControllerMode.JointImpedance)

    # 1. 시작 포즈와 목표 포즈 정의
    state, _ = cartesian_control.readOnce()
    start_matrix = np.array(state.O_T_EE).reshape((4, 4), order='F')

    # 시작 위치와 시작 회전(Quaternion) 추출
    start_pos = start_matrix[:3, 3]
    start_quat = R.from_matrix(start_matrix[:3, :3])

    # 목표 위치와 목표 회전 설정
    target_pos = np.array([0.4, -0.2, 0.4])
    # 예: 아래 방향을 바라보도록 설정 (Roll 180도)
    target_quat = R.from_euler('xyz', [np.pi, 0, 0])

    # Slerp 객체 생성 (시간 0일 때 start, 시간 1일 때 target)
    key_times = [0, 1]
    key_rotations = R.from_quat([start_quat.as_quat(), target_quat.as_quat()])
    slerp = Slerp(key_times, key_rotations)

    move_duration = 4.0
    time_elapsed = 0.0

    try:
        while True:
            state, duration = cartesian_control.readOnce()
            time_elapsed += duration.to_sec()
            t = min(time_elapsed / move_duration, 1.0)

            # Minimum Jerk 가중치 s (0 ~ 1)
            s = 10 * (t**3) - 15 * (t**4) + 6 * (t**5)

            # A. 위치 보간 (Lerp)
            current_pos = start_pos + s * (target_pos - start_pos)

            # B. 회전 보간 (Slerp)
            current_quat = slerp(s)
            current_rot_matrix = current_quat.as_matrix()

            # C. 4x4 행렬 재조립
            current_pose_matrix = np.eye(4)
            current_pose_matrix[:3, :3] = current_rot_matrix
            current_pose_matrix[:3, 3] = current_pos

            # D. Column-major 리스트로 변환하여 전송
            current_pose_flat = list(current_pose_matrix.flatten('F'))
            cartesian_control.writeOnce(CartesianPose(current_pose_flat))

            if t >= 1.0:
                print("목표 포즈 도달 완료.")
                target_state = robot.read_once()
                target_q = target_state.q
                break
    finally:
        del cartesian_control
        robot.stop()
        time.sleep(1.0)
        robot.automatic_error_recovery()

    # ---------------------------------------------------------
    # 3단계: Z 하강 및 접촉 감지
    # ---------------------------------------------------------
    print("\n3단계: Z축 하강 및 접촉 감지 시작...")
    active_control = robot.start_cartesian_velocity_control(ControllerMode.CartesianImpedance)

    # 순서대로: Joint Torque(7개), Joint Torque(7개), Cartesian Force(6개), Cartesian Force(6개)
    robot.set_collision_behavior(
        [60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0],
        [60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0],
        [60.0, 60.0, 60.0, 60.0, 60.0, 60.0],
        [60.0, 60.0, 60.0, 60.0, 60.0, 60.0]
    )

    target_force = 30.0  # 목표 정지 힘 (N)
    max_v_z = -0.1      # 하강 속도 (m/s), 안전을 위해 조금 낮춤
    ramp_time = 1.5
    time_start = time.time()
    print_counter = 0

    try:
        while True:
            state, _ = active_control.readOnce()
            time_now = time.time() - time_start

            current_force_z = abs(state.O_F_ext_hat_K[2])

            if print_counter % 100 == 0:
                print(f"현재 힘: {current_force_z:.2f}N / 목표: {target_force}N", end='\r', flush=True)
            print_counter += 1

            if current_force_z >= target_force:
                print(f"\n[접촉 확인] 목표 힘 도달: {current_force_z:.2f}N")
                break

            # 속도 램프업 (급격한 출발 방지)
            if time_now < ramp_time:
                v_z = max_v_z / 2.0 * (1.0 - np.cos(np.pi * (time_now / ramp_time)))
            else:
                v_z = max_v_z

            active_control.writeOnce(CartesianVelocities([0, 0, v_z, 0, 0, 0]))
    finally:
        del active_control
        robot.stop()
        time.sleep(1.5)
        robot.automatic_error_recovery()

    # ---------------------------------------------------------
    # 4단계: 원래 자세로 복귀 (Joint q 기준)
    # ---------------------------------------------------------
    print("\n4단계: 원래 자세로 복귀 시작...")
    time.sleep(0.2)

    try:
        return_generator = MotionGenerator(speed_factor=0.05, q_goal=target_q)
        return_control = robot.start_joint_position_control(ControllerMode.CartesianImpedance)
        while True:
            state, duration = return_control.readOnce()
            joint_positions = return_generator(state, duration.to_sec())
            return_control.writeOnce(joint_positions)
            if joint_positions.motion_finished:
                break
        del return_control
        robot.stop()
        print("복귀 완료.")
    except Exception as e:
        print(f"복귀 중 오류: {e}")
        robot.automatic_error_recovery()

if __name__ == "__main__":
    main()