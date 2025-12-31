import numpy as np
import time
from example_common import MotionGenerator, setDefaultBehaviour
from pylibfranka import CartesianVelocities, CartesianPose, ControllerMode, Robot

def main():
    robot = Robot("172.16.0.2")
    robot.automatic_error_recovery()
    setDefaultBehaviour(robot)

    # 시작 시 초기 자세 저장 (최종 복귀용 Joint 값)
    initial_state = robot.read_once()
    initial_q = initial_state.q

    # ---------------------------------------------------------
    # 2단계: 특정 카테지안 위치(준비 자세)로 이동
    # ---------------------------------------------------------
    # 목표 위치 설정 [X, Y, Z] (단위: m)
    # ※ DESK에서 설정한 EE 기준이므로 '막대 끝단'의 좌표입니다.
    target_ready_pos = [0.4, -0.2, 0.4]
    print(f"준비 자세(Cartesian)로 이동 중: {target_ready_pos}...")

    # 카테시안 포즈 제어 시작
    cartesian_control = robot.start_cartesian_pose_control(ControllerMode.JointImpedance)

    state, _ = cartesian_control.readOnce()
    start_pose = np.array(state.O_T_EE) # 현재 4x4 행렬 저장

    # 목표 포즈 행렬 생성 (회전은 유지하고 위치만 변경)
    goal_pose = start_pose.copy()
    goal_pose[12] = target_ready_pos[0] # X
    goal_pose[13] = target_ready_pos[1] # Y
    goal_pose[14] = target_ready_pos[2] # Z

    move_duration = 4.0 # 4초 동안 이동
    time_elapsed = 0.0

    try:
        while True:
            state, duration = cartesian_control.readOnce()
            time_elapsed += duration.to_sec()

            # 0.0 ~ 1.0 사이의 정규화된 시간
            t = min(time_elapsed / move_duration, 1.0)

            # Minimum Jerk 궤적 가중치 (부드러운 가감속)
            s = 10 * (t**3) - 15 * (t**4) + 6 * (t**5)

            # 현재 스텝의 포즈 계산 (선형 보간)
            current_step_pose = start_pose + s * (goal_pose - start_pose)

            # 명령 전송
            cartesian_control.writeOnce(CartesianPose(list(current_step_pose)))

            if t >= 1.0:
                print("준비 위치 도달 완료.")
                break
    finally:
        del cartesian_control
        robot.stop()
        time.sleep(1.0)
        robot.automatic_error_recovery()

    # ---------------------------------------------------------
    # 3단계: Z 하강 및 접촉 감지 (기존과 동일)
    # ---------------------------------------------------------
    print("Z축 하강 시작...")
    active_control = robot.start_cartesian_velocity_control(ControllerMode.CartesianImpedance)

    target_force = 10.0
    max_v_z = -0.1
    ramp_time = 1.5
    time_start = time.time()
    print_counter = 0

    try:
        while True:
            state, duration = active_control.readOnce()
            time_elapsed = time.time() - time_start

            tcp_z = state.O_T_EE[14]
            current_force_z = abs(state.O_F_ext_hat_K[2])

            if print_counter % 100 == 0:
                print(f"TCP Z: {tcp_z:.4f}m | 힘: {current_force_z:.2f}N", end='\r', flush=True)
            print_counter += 1

            if current_force_z >= target_force:
                print(f"\n[접촉 확인] 힘: {current_force_z:.2f}N")
                break

            if time_elapsed < ramp_time:
                v_z = max_v_z / 2.0 * (1.0 - np.cos(np.pi * (time_elapsed / ramp_time)))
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
    try:
        return_generator = MotionGenerator(speed_factor=0.2, q_goal=initial_q)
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