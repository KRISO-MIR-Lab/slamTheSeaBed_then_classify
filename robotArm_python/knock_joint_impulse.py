import time
import numpy as np
from pylibfranka import Robot, Torques

class TrajectoryGenerator:
    """실시간성을 고려한 5차 다항식 궤적 생성기"""
    def __init__(self, start_q, goal_q, duration):
        self.start_q = np.array(start_q)
        self.goal_q = np.array(goal_q)
        self.duration = duration
        self.start_time = None

    def get_q(self, current_time):
        if self.start_time is None:
            self.start_time = current_time

        t = min((current_time - self.start_time) / self.duration, 1.0)
        # Minimum jerk profile (5th order polynomial)
        s = 10 * (t**3) - 15 * (t**4) + 6 * (t**5)
        return self.start_q + s * (self.goal_q - self.start_q)

    def is_finished(self, current_time):
        if self.start_time is None: return False
        return (current_time - self.start_time) >= self.duration

def main():
    # 로봇 IP 및 초기화
    robot_ip = "172.16.0.2"
    robot = Robot(robot_ip)
    robot.automatic_error_recovery()

    # 1. 초기 상태 기록 및 기준점 설정
    actual_start_state = robot.read_once()
    q_actual_current = np.array(actual_start_state.q)

    # 사용자가 원하는 초기 시작 자세 (실험 기준점)
    q_desired_start = np.array([0.0, -0.3, 0.0, -1.8, 0.0, 1.5, 0.0])

    # 타격 및 준비 자세 계산
    q_ready = q_desired_start.copy()
    q_ready[3] -= 0.2 # 준비 위치
    q_impact = q_ready.copy()
    q_impact[3] -= 0.2 # 타격 목표 위치 (벽면보다 깊게 설정)

    # 제어 파라미터
    stiffness = np.array([400.0] * 7)
    damping = np.array([2.0 * np.sqrt(k) for k in stiffness])
    force_threshold = 7.0 # 충격 감지 임계값 (N)

    # 2. 하드웨어 안전 임계값 상향 (Reflex 방지)
    robot.set_collision_behavior(
        [100.0]*7, [100.0]*7,
        [100.0, 100.0, 100.0, 50.0, 50.0, 50.0],
        [100.0, 100.0, 100.0, 50.0, 50.0, 50.0]
    )

    # 토크 변화율 제한 (Nm/ms) - Discontinuity 에러 해결의 핵심
    MAX_TORQUE_DELTA = 1.0
    last_tau_cmd = np.zeros(7)

    try:
        model = robot.load_model()
        active_control = robot.start_torque_control()

        # 제어 시작 시점의 초기 토크 동기화
        st, _ = active_control.readOnce()
        last_tau_cmd = np.array(model.coriolis(st))

        # 실험 시퀀스: (목표각도, 이동시간, 충격감지여부, 압력유지시간)
        phases = [
            (q_desired_start, 3.0, False, 0.0), # 시작 위치로 부드럽게 이동
            (q_ready, 2.0, False, 0.0),         # 준비 위치
            (q_impact, 0.8, True, 10.0),         # 타격 후 3초간 유지 (파쇄 음향 수집)
            (q_desired_start, 2.0, False, 0.0)  # 복귀
        ]

        current_q_d_start = q_actual_current.copy()

        for goal_q, duration, check_impact, press_duration in phases:
            traj = TrajectoryGenerator(current_q_d_start, goal_q, duration)
            is_pressing = False
            press_start_time = None
            fixed_q_d = None

            while True:
                now = time.time()
                state, _ = active_control.readOnce()
                q, dq = np.array(state.q), np.array(state.dq)
                coriolis = np.array(model.coriolis(state))

                # [충격 감지 및 모드 전환 로직]
                if check_impact and not is_pressing:
                    force_z = abs(state.O_F_ext_hat_K[2] - actual_start_state.O_F_ext_hat_K[2])
                    if force_z > force_threshold:
                        is_pressing = True
                        press_start_time = now
                        fixed_q_d = traj.get_q(now) # 접촉 순간의 목표 위치 고정
                        # 루프 밖에서 출력하면 실시간성이 깨지므로 최소화

                # [목표 각도 결정]
                if is_pressing:
                    q_d = fixed_q_d
                    # 압력 유지 시간이 끝나면 다음 단계로 이동
                    if (now - press_start_time) >= press_duration:
                        current_q_d_start = q_d.copy()
                        break
                else:
                    q_d = traj.get_q(now)
                    if traj.is_finished(now):
                        current_q_d_start = goal_q.copy()
                        break

                # [임피던스 제어 법칙 계산]
                # tau = -K(q - q_d) - D(dq) + coriolis
                tau_calc = -stiffness * (q - q_d) - damping * dq + coriolis

                # [Slew Rate Limiter: 토크 급변 방지]
                tau_cmd = np.zeros(7)
                for i in range(7):
                    diff = np.clip(tau_calc[i] - last_tau_cmd[i], -MAX_TORQUE_DELTA, MAX_TORQUE_DELTA)
                    tau_cmd[i] = last_tau_cmd[i] + diff

                # 로봇에 토크 전송
                active_control.writeOnce(Torques(tau_cmd.tolist()))
                last_tau_cmd = tau_cmd.copy()

        print("실험이 성공적으로 완료되었습니다.")

    except Exception as e:
        print(f"\n제어 중 에러 발생: {e}")
    finally:
        robot.stop()

if __name__ == "__main__":
    main()