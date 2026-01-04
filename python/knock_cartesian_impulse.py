import time
import numpy as np
from pylibfranka import Robot, Torques

class CartesianTrajectoryGenerator:
    def __init__(self, start_pose, goal_pose, duration):
        self.start_pose = np.array(start_pose)
        self.goal_pose = np.array(goal_pose)
        self.duration = duration
        self.start_time = time.time()

    def get_pose(self):
        t = min((time.time() - self.start_time) / self.duration, 1.0)
        s = 10 * (t**3) - 15 * (t**4) + 6 * (t**5)
        current_pose = self.start_pose.copy()
        current_pose[12:15] = self.start_pose[12:15] + s * (self.goal_pose[12:15] - self.start_pose[12:15])
        return current_pose

    def is_finished(self):
        return (time.time() - self.start_time) >= self.duration

def main():
    robot_ip = "172.16.0.2"
    robot = Robot(robot_ip)
    robot.automatic_error_recovery()

    # 안전 설정
    robot.set_collision_behavior([100.0]*7, [100.0]*7, [100.0]*6, [100.0]*6)

    try:
        model = robot.load_model()
        # 토크 제어 루프 시작
        active_control = robot.start_torque_control()

        # [핵심 수정] 루프 진입 후 첫 번째 상태를 읽어 '진짜' 시작 위치를 잡음
        state, _ = active_control.readOnce()
        x_start = np.array(state.O_T_EE)
        base_force_z = state.O_F_ext_hat_K[2]

        # 현재 위치를 기준으로 상대적 목표 설정
        x_ready = x_start.copy()
        x_ready[14] -= 0.15 # 10cm 수직 하강
        x_impact = x_ready.copy()
        x_impact[14] -= 0.5 # 추가 5cm 하강

        # 제어 파라미터
        k_cart = np.array([100.0, 100.0, 100.0, 30.0, 30.0, 30.0])
        d_cart = 2.0 * np.sqrt(k_cart)

        phases = [
            (x_ready, 4.0, False, "1. 타격 준비 지점으로 수직 이동"),
            (x_impact, 1.0, True,  "2. 타격 수행 (수직 하강)"),
            (x_ready, 3.0, False, "3. 타격 준비 지점으로 수직 복귀")
        ]

        # 이전 단계의 목표 포즈를 저장할 변수
        last_goal_pose = x_start.copy()
        last_tau_commanded = np.zeros(7)
        max_torque_rate = 1.0  # Nm/ms (안전한 변화폭)

        for goal_x, duration, check_impact, name in phases:
            print(f"--- {name} 시작 ---")
            traj = CartesianTrajectoryGenerator(last_goal_pose, goal_x, duration)

            while not traj.is_finished():
                state, _ = active_control.readOnce()
                q, dq = np.array(state.q), np.array(state.dq)

                # 중력 및 코리올리 보상 (예제 기준 coriolis 사용)
                # 만약 로봇이 아래로 처진다면 gravity = np.array(model.gravity(state))를 더하십시오.
                coriolis = np.array(model.coriolis(state))
                gravity = np.array(model.gravity(state)) # 중력 토크 추가

                # 자코비안 재배열 (6x7)
                jacobian = np.array(model.zero_jacobian(state)).reshape(6, 7)
                x_current = np.array(state.O_T_EE)

                # 카테지안 오차 및 속도 계산
                dx = np.zeros(6)
                dx[0:3] = traj.get_pose()[12:15] - x_current[12:15]
                v_current = jacobian @ dq

                # 가상 힘 -> 토크 변환
                f_task = k_cart * dx - d_cart * v_current
                tau_task = jacobian.T @ f_task
                tau_cmd = tau_task + coriolis

                if last_tau_commanded.any():
                    diff = tau_cmd - last_tau_commanded
                    # 변화량이 제한치를 넘으면 절삭
                    tau_cmd = last_tau_commanded + np.clip(diff, -max_torque_rate, max_torque_rate)

                last_tau_commanded = tau_cmd

                if check_impact:
                    force_delta_z = abs(state.O_F_ext_hat_K[2] - base_force_z)
                    if force_delta_z > 15.0:
                        print(f"충격 감지! ({force_delta_z:.2f}N)")
                        break

                # 토크 명령 전송
                active_control.writeOnce(Torques(tau_cmd.tolist()))

            # 다음 단계를 위해 현재의 목표 포즈를 갱신
            last_goal_pose = traj.get_pose()

        print("모든 시퀀스 완료.")

    except Exception as e:
        print(f"에러 발생: {e}")
    finally:
        robot.stop()

if __name__ == "__main__":
    main()