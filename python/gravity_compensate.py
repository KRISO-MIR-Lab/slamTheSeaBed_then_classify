import numpy as np
import time
from pylibfranka import Torques, Robot

def main():
    robot = Robot("172.16.0.2")
    robot.automatic_error_recovery()

    print("\n--- 적용 이전 안전 검사: 외부 힘 측정 중 ---")
    state = robot.read_once() #
    # O_F_ext_hat_K는 기저 좌표계 기준의 외력(Wrench)입니다.
    ext_force_x = state.O_F_ext_hat_K[0]
    ext_force_y = state.O_F_ext_hat_K[1]
    ext_force_z = state.O_F_ext_hat_K[2]

    print(f"적용 이전 측정된 외력 -> X: {ext_force_x:.2f}N, Y: {ext_force_y:.2f}N, Z: {ext_force_z:.2f}N")


# 2. EE(막대) 정보 직접 입력 (이전 계산값 기준)
    # 총 길이: 1cm + 1.5cm + 20cm = 22.5cm (0.225m)
    mass = 0.4626
    f_x_cload = [0.0, 0.0, 0.0733] # 질량 중심 (Z축 방향 7.33cm)

    # 관성 텐서 (3x3 행렬의 9개 원소 리스트)
    inertia = [
        0.002458, 0.0,      0.0,
        0.0,      0.002458, 0.0,
        0.0,      0.0,      0.000148
    ]

    print(f"로봇에 EE 정보 설정 중: {mass}kg...")
    # 로봇 모델에 하중 정보를 반영합니다.
    # robot.set_load(mass, f_x_cload, inertia)

    # EE(TCP) 프레임을 막대 끝단으로 설정 (Z축 22.5cm 이동)
    F_T_EE = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.225, 1.0
    ]
    # robot.set_EE(F_T_EE)

    # 3. 외력 확인 (Safety Check)
    print("\n--- 적용 이후 안전 검사: 외부 힘 측정 중 ---")
    state = robot.read_once() #
    # O_F_ext_hat_K는 기저 좌표계 기준의 외력(Wrench)입니다.
    ext_force_x = state.O_F_ext_hat_K[0]
    ext_force_y = state.O_F_ext_hat_K[1]
    ext_force_z = state.O_F_ext_hat_K[2]

    print(f"적용 이후 측정된 외력 -> X: {ext_force_x:.2f}N, Y: {ext_force_y:.2f}N, Z: {ext_force_z:.2f}N")

    # 모든 축의 외력 절대값이 1N 이하인지 확인
    if abs(ext_force_x) > 1.0 or abs(ext_force_y) > 1.0 or abs(ext_force_z) > 2.0:
        print("경고: 외력이 1N을 초과합니다. 하중 설정이나 로봇 상태를 확인하세요.")
        print("안전을 위해 프로그램을 종료합니다.")
        return

    print("안전 검사 통과: 중력 보상을 시작합니다.\n")

    try:
        model = robot.load_model()
        active_control = robot.start_torque_control()

        print("중력 보상 모드 시작 (Ramp-up 적용 중...)")

        time_elapsed = 0.0
        ramp_duration = 2.0  # 2초 동안 서서히 토크를 올림

        while True:
            state, duration = active_control.readOnce()
            time_elapsed += duration.to_sec()

            # tau_gravity = np.array(model.gravity(state))
            tau_coriolis = np.array(model.coriolis(state))
            tau_damping = -1.0 * np.array(state.dq)

            ramp_factor = min(time_elapsed / ramp_duration, 1.0)

            tau_cmd = ramp_factor * (tau_coriolis + tau_damping)

            active_control.writeOnce(Torques(tau_cmd.tolist()))
    except KeyboardInterrupt:
        print("\n 내가 키보드로 멈춤")
    except Exception as e:
        print(f"오류 발생: {e}")
    finally:
        robot.stop()

if __name__ == "__main__":
    main()