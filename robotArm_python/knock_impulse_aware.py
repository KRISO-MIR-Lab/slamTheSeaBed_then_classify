#!/usr/bin python3

import numpy as np
import time
import argparse
import os
import gc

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

        self.TARGET_QUAT = R.from_euler('xyz', [np.pi, 0, 0])

    def set_base_yaw(self, yaw_deg):
        """
        1번 조인트를 yaw_deg 만큼 돌린 자세에서 작업할 때, 목표 EE 자세도 베이스 z축으로 같이 돌린다.
        (돌리지 않으면 move_to_ready 가 EE 를 원래 방향으로 되돌리느라 다른 조인트가 움직인다.)
        yaw_deg = 0 이면 기존과 동일.
        """
        self.TARGET_QUAT = R.from_euler('z', yaw_deg, degrees=True) * R.from_euler('xyz', [np.pi, 0, 0])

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
        # time.sleep(3.0)
        self.robot.automatic_error_recovery()

    def move_to_ready(self, move_position = None, duration=3.0):
        print("Phase 1: 준비 자세로 이동 중...")
        self.robot.set_collision_behavior([200.0]*7, [200.0]*7, [200.0]*6, [200.0]*6)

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

                curr_pos = start_pos + s * (move_position - start_pos)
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

    def execute_nudge_cycle(self, tgt_vel, f_threshold=None, f_grad_limit=None, press=True, min_z=None):
        """press=False 이면 충돌 감지 직후 누름 단계를 건너뛰고 바로 후퇴한다 (지면 높이 측정용).

        min_z 를 주면 하강 깊이 제한이 켜진다: 충돌이 감지되지 않은 채 EE z 가 min_z 에 닿기 직전이면
        (최저점이 min_z 가 되도록) 감속해 후퇴하고 stats['depth_limit']=True, task_completed=False 로 반환한다.
        충돌 감지 조건과 누름·후퇴 동작은 바꾸지 않는다."""
        import time
        
        # 1. 제어 파라미터
        SAFE_ACCEL = 2.0   
        SAFE_JERK = 800.0 
        
        PRESS_VELOCITY = -0.02   
        PRESS_FORCE_LIMIT = 15.0 
        MAX_PRESS_DEPTH = 0.02   
        
        RETRACT_VELOCITY = 0.1   

        if f_threshold is None: f_threshold = self.F_THRESHOLD
        if f_grad_limit is None: f_grad_limit = self.F_GRAD_LIMIT

        self.robot.set_collision_behavior(
            [200.0]*7, [200.0]*7, [200.0]*6, [200.0]*6
        )
        # [Reflex 방지 2] Z축 강성 400.0으로 더 낮춤 (스프링처럼 동작하여 튕김 흡수)
        self.robot.set_cartesian_impedance([2000.0, 2000.0, 1000.0, 200.0, 200.0, 200.0])

        control = self.robot.start_cartesian_velocity_control(ControllerMode.CartesianImpedance)
        jerk_limiter = JerkLimiter(SAFE_ACCEL, SAFE_JERK)

        raw_data_log = [] 
        metrics = {
            'impact_pos': [0, 0, 0],
            'impact_time': 0.0,
            'min_z': 10.0,
            'max_f_z': 0.0,
            'max_f_xy': 0.0,
            'eff_mass': 0.0,
            'contact_end_time': None
        }

        # 상태 플래그
        is_impacted = False
        is_pressing = False
        is_retracting = False
        task_completed = False 
        error_msg = None   # 사이클 중 발생한 예외 내용 (진단 기록용)
        debug_msg = []

        # 제어 변수
        current_v_z = 0.0 # 명령 속도 (JerkLimiter 내부 상태)
        prev_f_z = 0.0
        target_v_z = 0.0
        retract_v_target = 0.0
        
        surface_z = -999.0 
        warmup = 100
        baseline_sum, baseline_n, baseline_checked = 0.0, 0, False
        baseline_fz, baseline_exceeded = 0.0, False
        depth_limited = False

        try:
            while True:
                state, duration = control.readOnce()
                now = time.time()
                # dt = duration.to_sec() if duration.to_sec() > 0 else 0.001
                dt = 0.001  # 고정된 dt 사용

                row = np.hstack([
                    [now],
                    state.O_T_EE[12:15],
                    state.O_F_ext_hat_K,
                    state.q,
                    state.tau_ext_hat_filtered
                ])

                f_ext = state.O_F_ext_hat_K
                f_z = abs(f_ext[2])
                f_xy = np.sqrt(f_ext[0]**2 + f_ext[1]**2)
                curr_pos = state.O_T_EE
                cx, cy, cz = curr_pos[12], curr_pos[13], curr_pos[14]

                if warmup > 0:
                    control.writeOnce(CartesianVelocities([0.0]*6))
                    warmup -= 1
                    prev_f_z = f_z
                    baseline_sum += f_ext[2]
                    baseline_n += 1
                    continue

                # [기준 힘 검사] 하강 전(정지 상태) Fz 평균이 이미 힘 임계값 이상이면 힘 조건이
                # 접촉 없이도 만족되어 오검출된다. 내려가지 않고 실패로 반환한다.
                if not baseline_checked:
                    baseline_checked = True
                    baseline_fz = baseline_sum / max(baseline_n, 1)
                    if abs(baseline_fz) >= f_threshold:
                        baseline_exceeded = True
                        debug_msg.append(f"[Abort] 접촉 전 기준 Fz = {baseline_fz:+.2f} N 가 힘 임계값 "
                                         f"{f_threshold:.2f} N 이상입니다. 하강하지 않았습니다. "
                                         f"(Desk 의 엔드이펙터 질량/무게중심 설정과 실제 장착물을 확인하세요)")
                        break

                # raw_data_log.append([now, f_z, cz, f_xy])
                raw_data_log.append(row)
                
                f_grad = (f_z - prev_f_z) / dt
                prev_f_z = f_z

                if is_impacted:
                    if cz < metrics['min_z']: metrics['min_z'] = cz
                    if f_z > metrics['max_f_z']: metrics['max_f_z'] = f_z
                    if f_xy > metrics['max_f_xy']: metrics['max_f_xy'] = f_xy

                # === SIMPLE STATE MACHINE ===
                if not is_impacted:
                    # [State 1] 접근
                    target_v_z = tgt_vel
                    
                    # 충돌 감지 조건
                    if (f_z > f_threshold) and (f_grad > f_grad_limit):
                        is_impacted = True
                        is_pressing = press
                        
                        surface_z = cz
                        metrics['impact_pos'] = [cx, cy, cz]
                        metrics['impact_time'] = now
                        metrics['eff_mass'] = self.get_effective_mass_z(state)
                        metrics['min_z'] = cz 
                        debug_msg.append(f"!!! TOUCHDOWN !!! Depth: {cz:.4f}m, Force: {f_z:.1f}N")
                        
                        # [핵심] 멈추지 않고 Press 속도로 전환 (JerkLimiter가 부드럽게 연결)
                        target_v_z = PRESS_VELOCITY

                        if not press:
                            # 누름 없이 바로 후퇴
                            is_retracting = True
                            retract_v_target = RETRACT_VELOCITY
                            target_v_z = RETRACT_VELOCITY

                    # [깊이 제한] 감지 없이 min_z 근처까지 내려왔다 -> 지금 감속해야 최저점이 min_z
                    elif (min_z is not None) and (cz - min_z <= (current_v_z ** 2) / (2.0 * SAFE_ACCEL)):
                        depth_limited = True
                        is_impacted = True      # 접근 상태 종료 (충돌로 기록하지는 않음)
                        is_pressing = False
                        is_retracting = True
                        retract_v_target = RETRACT_VELOCITY
                        target_v_z = RETRACT_VELOCITY
                        surface_z = cz
                        metrics['impact_pos'] = [cx, cy, cz]
                        metrics['impact_time'] = now
                        metrics['min_z'] = cz
                        debug_msg.append(f"[Depth limit] 충돌 감지 없이 z = {cz:.4f} m 까지 내려와 후퇴합니다 "
                                         f"(min_z {min_z:.4f} m, 이때 |Fz| {f_z:.1f} N).")

                elif is_pressing:
                    # [State 2] 누르기 (Pressing)
                    # 별도의 복잡한 로직 없이 목표 속도만 유지 -> 로봇이 힘을 주며 밀고 들어감
                    target_v_z = PRESS_VELOCITY
                    
                    depth_from_surface = surface_z - cz
                    
                    # 종료 조건 체크
                    if (f_z >= PRESS_FORCE_LIMIT) or (depth_from_surface >= MAX_PRESS_DEPTH):
                        is_pressing = False
                        is_retracting = True
                        retract_v_target = RETRACT_VELOCITY 
                        debug_msg.append(f"Press End. MaxF: {f_z:.1f}N, Depth: {depth_from_surface*1000:.1f}mm")

                elif is_retracting:
                    # [State 3] 후퇴
                    target_v_z = retract_v_target
                    
                    if f_z < 1.0 and metrics['contact_end_time'] is None:
                        metrics['contact_end_time'] = now
                        
                    if cz > surface_z + 0.05:
                        is_retracting = False
                        target_v_z = 0.0
                        task_completed = True
                
                else:
                    if abs(current_v_z) < 0.001: break

                # 명령 전송 (JerkLimiter 적용)
                current_v_z, _ = jerk_limiter.update(current_v_z, target_v_z)
                control.writeOnce(CartesianVelocities([0.0, 0.0, current_v_z, 0.0, 0.0, 0.0]))

        except Exception as e:
            print(f"Error during strike: {e}")
            error_msg = f"{type(e).__name__}: {e}"
            task_completed = False
        finally:
            del control
            self.recover()
            
            if depth_limited:
                task_completed = False
            for msg in debug_msg: print(msg)

            raw_data = np.array(raw_data_log) if raw_data_log else np.empty((0, 4))
            pen_depth = max(0.0, metrics['impact_pos'][2] - metrics['min_z'])
            duration = (metrics['contact_end_time'] - metrics['impact_time']) if metrics['contact_end_time'] else 0.0
            
            final_stats = {
                'peak_force': metrics['max_f_z'],
                'impact_x': metrics['impact_pos'][0],
                'impact_y': metrics['impact_pos'][1],
                'impact_z': metrics['impact_pos'][2],
                'penetration_depth': pen_depth,
                'contact_duration': duration,
                'peak_force_xy': metrics['max_f_xy'],
                'eff_mass': metrics['eff_mass'],
                'baseline_fz': baseline_fz,
                'baseline_exceeded': baseline_exceeded,
                'depth_limit': depth_limited,
                'error': error_msg
            }
            return raw_data, final_stats, task_completed

    def execute_nocontact_cycle(self, tgt_vel, stop_z, f_threshold=None, f_grad_limit=None):
        """
        무접촉 사이클: tgt_vel 로 하강하다가 EE z 가 stop_z 에 닿기 직전에 감속해
        (최저점이 stop_z 가 되도록) 0.1 m/s 로 후퇴하고, stop_z + 0.05 를 넘으면 종료한다.
        제어 설정(임피던스, 가속/저크 제한, 워밍업)과 반환 형식은 execute_nudge_cycle 과 같다.

        하강 중 충돌 감지 조건(f_z > f_threshold and f_grad > f_grad_limit)이 만족되면
        즉시 후퇴하고 stats['unexpected_contact']=True, task_completed=False 로 반환한다.
        """
        import time

        SAFE_ACCEL = 2.0
        SAFE_JERK = 800.0
        RETRACT_VELOCITY = 0.1

        if f_threshold is None: f_threshold = self.F_THRESHOLD
        if f_grad_limit is None: f_grad_limit = self.F_GRAD_LIMIT

        self.robot.set_collision_behavior(
            [200.0]*7, [200.0]*7, [200.0]*6, [200.0]*6
        )
        self.robot.set_cartesian_impedance([2000.0, 2000.0, 1000.0, 200.0, 200.0, 200.0])

        control = self.robot.start_cartesian_velocity_control(ControllerMode.CartesianImpedance)
        jerk_limiter = JerkLimiter(SAFE_ACCEL, SAFE_JERK)

        raw_data_log = []
        metrics = {
            'turn_pos': [0, 0, 0],      # 후퇴로 전환한 위치
            'min_pos': [0, 0, 10.0],    # 실제 최저점
            'max_f_z': 0.0,
            'max_f_xy': 0.0,
        }

        is_descending = True
        is_retracting = False
        task_completed = False
        unexpected_contact = False
        error_msg = None   # 사이클 중 발생한 예외 내용 (진단 기록용)
        debug_msg = []

        current_v_z = 0.0
        prev_f_z = 0.0
        target_v_z = 0.0
        retract_ref_z = stop_z
        warmup = 100

        try:
            while True:
                state, duration = control.readOnce()
                now = time.time()
                dt = 0.001  # 고정된 dt 사용

                row = np.hstack([
                    [now],
                    state.O_T_EE[12:15],
                    state.O_F_ext_hat_K,
                    state.q,
                    state.tau_ext_hat_filtered
                ])

                f_ext = state.O_F_ext_hat_K
                f_z = abs(f_ext[2])
                f_xy = np.sqrt(f_ext[0]**2 + f_ext[1]**2)
                curr_pos = state.O_T_EE
                cx, cy, cz = curr_pos[12], curr_pos[13], curr_pos[14]

                if warmup > 0:
                    control.writeOnce(CartesianVelocities([0.0]*6))
                    warmup -= 1
                    prev_f_z = f_z
                    continue

                raw_data_log.append(row)

                f_grad = (f_z - prev_f_z) / dt
                prev_f_z = f_z

                if f_z > metrics['max_f_z']: metrics['max_f_z'] = f_z
                if f_xy > metrics['max_f_xy']: metrics['max_f_xy'] = f_xy
                if cz < metrics['min_pos'][2]: metrics['min_pos'] = [cx, cy, cz]

                if is_descending:
                    target_v_z = tgt_vel

                    # 현재 명령 속도에서 멈추는 데 필요한 거리 (v^2 / 2a)
                    brake_dist = (current_v_z ** 2) / (2.0 * SAFE_ACCEL)

                    if (f_z > f_threshold) and (f_grad > f_grad_limit):
                        # [안전] 닿으면 안 되는데 닿음 -> 즉시 후퇴
                        unexpected_contact = True
                        is_descending = False
                        is_retracting = True
                        retract_ref_z = cz
                        metrics['turn_pos'] = [cx, cy, cz]
                        target_v_z = RETRACT_VELOCITY
                        debug_msg.append(f"!!! UNEXPECTED CONTACT !!! z: {cz:.4f}m, Force: {f_z:.1f}N")

                    elif cz - stop_z <= brake_dist:
                        is_descending = False
                        is_retracting = True
                        retract_ref_z = stop_z
                        metrics['turn_pos'] = [cx, cy, cz]
                        target_v_z = RETRACT_VELOCITY
                        debug_msg.append(f"No-contact turn at z: {cz:.4f}m (stop_z: {stop_z:.4f}m)")

                elif is_retracting:
                    target_v_z = RETRACT_VELOCITY

                    if cz > retract_ref_z + 0.05:
                        is_retracting = False
                        target_v_z = 0.0
                        task_completed = not unexpected_contact

                else:
                    if abs(current_v_z) < 0.001: break

                current_v_z, _ = jerk_limiter.update(current_v_z, target_v_z)
                control.writeOnce(CartesianVelocities([0.0, 0.0, current_v_z, 0.0, 0.0, 0.0]))

        except Exception as e:
            print(f"Error during no-contact cycle: {e}")
            error_msg = f"{type(e).__name__}: {e}"
            task_completed = False
        finally:
            del control
            self.recover()

            for msg in debug_msg: print(msg)

            raw_data = np.array(raw_data_log) if raw_data_log else np.empty((0, 24))
            min_z = metrics['min_pos'][2]

            final_stats = {
                'peak_force': metrics['max_f_z'],       # 사이클 전체의 |Fz| 최대값
                'impact_x': metrics['min_pos'][0],
                'impact_y': metrics['min_pos'][1],
                'impact_z': min_z,                      # 충돌이 없으므로 최저점 z
                'penetration_depth': 0.0,
                'contact_duration': 0.0,
                'peak_force_xy': metrics['max_f_xy'],
                'eff_mass': 0.0,
                'turn_z': metrics['turn_pos'][2],
                'unexpected_contact': unexpected_contact,
                'error': error_msg
            }
            return raw_data, final_stats, task_completed

    def execute_strike_cycle(self, tgt_vel, f_threshold=None, f_grad_limit=None):
        import time
        import numpy as np

        print("\n=== Impact-Aware Strike 시작 ===")

        # 1. 초기 파라미터 안전하게 하향 조정
        SAFE_ACCEL = 3.2  # m/s^2
        SAFE_JERK = 1500.0 # m/s^3
        task_completed = False

        # 2. 임계값 설정
        if f_threshold is None:
            f_threshold = self.F_THRESHOLD
        if f_grad_limit is None:
            f_grad_limit = self.F_GRAD_LIMIT

        print(f"Target Vel: {tgt_vel} m/s")
        print(f"Thresholds -> Force: {f_threshold}N, Gradient: {f_grad_limit}N/s")

        self.robot.set_collision_behavior(
            [200.0]*7, [200.0]*7, [200.0]*6, [200.0]*6
        )
        self.robot.set_cartesian_impedance([2000.0, 2000.0, 1000.0, 200.0, 200.0, 200.0])

        control = self.robot.start_cartesian_velocity_control(ControllerMode.CartesianImpedance)

        jerk_limiter = JerkLimiter(SAFE_ACCEL, SAFE_JERK)

        # [변경 1] force_log 제거, raw_data_log만 유지
        raw_data_log = [] 

        # [NEW] 물성 추정을 위한 임시 변수들
        impact_metrics = {
            'impact_pos': [0, 0, 0],    # 충돌 순간 좌표
            'impact_time': 0.0,         # 충돌 시작 시간
            'min_z': 10.0,              # 최대 침투 깊이 계산용
            'max_f_xy': 0.0,            # 미끄러짐(Slip) 예측용 수평 힘
            'eff_mass': 0.0,            # 충돌 순간 유효 질량
            'contact_end_time': None     # 후퇴 시작 시간 (접촉 종료 근사)
        }

        # 제어 루프 변수
        current_v_z = 0.0
        prev_f_z = 0.0
        is_impacted = False
        is_retracting = False
        start_retract_pos = 0.0
        target_v_z = 0.0
        retract_v_target = 0.0
        warmup_steps = 100

        try:
            while True:
                state, duration = control.readOnce()
                now = time.time() # 현재 시간
                dt = duration.to_sec()
                if dt == 0: dt = 0.001

                # 1. 센서 데이터 추출
                f_ext = state.O_F_ext_hat_K
                f_z = abs(f_ext[2])
                f_xy = np.sqrt(f_ext[0]**2 + f_ext[1]**2) # 수평 방향 힘 크기

                curr_pos = state.O_T_EE # 12,13,14 index가 x,y,z
                curr_x, curr_y, curr_z = curr_pos[12], curr_pos[13], curr_pos[14]

                # --- [Warm-up Phase] ---
                if warmup_steps > 0:
                    control.writeOnce(CartesianVelocities([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
                    warmup_steps -= 1
                    prev_f_z = f_z
                    continue                
                
                raw_data_log.append([now, f_z])

                f_grad = (f_z - prev_f_z) / dt
                prev_f_z = f_z

                # 상태 머신
                if not is_impacted:
                    target_v_z = tgt_vel
                    if (f_z > f_threshold) and (f_grad > f_grad_limit):
                        is_impacted = True
                        is_retracting = True
                        start_retract_pos = curr_z

                        impact_metrics['impact_pos'] = [curr_x, curr_y, curr_z]
                        impact_metrics['impact_time'] = now
                        impact_metrics['eff_mass'] = self.get_effective_mass_z(state)
                        impact_metrics['min_z'] = curr_z # 초기화

                        m_eff = self.get_effective_mass_z(state)
                        raw_retract_v = abs(tgt_vel) * self.RESTITUTION_COEFF
                        scale_factor = 1.0 / np.sqrt(max(m_eff, 0.1))
                        retract_v_target = np.clip(raw_retract_v * scale_factor * 2.0, 0.2, 0.8)

                        print(f"!!! IMPACT !!! Force: {f_z:.2f}N, Retract Vel: {retract_v_target:.3f}")

                elif is_retracting:
                    target_v_z = retract_v_target
                    
                    if f_z < 0.5 and impact_metrics['contact_end_time'] is None:
                        impact_metrics['contact_end_time'] = now
                    
                    if curr_z > start_retract_pos + 0.05:
                        is_retracting = False
                        target_v_z = 0.0
                        task_completed = True
                        print("후퇴 완료, 동작 종료로 전환.")
                else:
                    target_v_z = 0.0
                    if abs(current_v_z) < 0.001:
                        print("동작 완료.")
                        break

                current_v_z, curr_accel = jerk_limiter.update(current_v_z, target_v_z)
                control.writeOnce(CartesianVelocities([0.0, 0.0, current_v_z, 0.0, 0.0, 0.0]))

        except KeyboardInterrupt:
            print("사용자 중단")
        except Exception as e:
            print(f"에러 발생: {e}")
        finally:
            del control
            self.recover()

            raw_data = np.array(raw_data_log) if raw_data_log else np.empty((0, 2))

            if raw_data.size > 0:
                # 2번째 열(Index 1)이 외력(Force) 데이터임
                f_data = raw_data[:, 1] 
                
                base_stats = {
                    'peak_force': np.max(f_data),
                    'mean_force': np.mean(f_data),
                    'median_force': np.median(f_data),
                    'std_force': np.std(f_data),
                    'min_force': np.min(f_data)
                }
            else:
                base_stats = {
                    'peak_force': 0.0, 'mean_force': 0.0,
                    'median_force': 0.0, 'std_force': 0.0, 'min_force': 0.0
                }
            
            # 침투 깊이 = 충돌 지점 Z - 최대 깊이 Z
            pen_depth = impact_metrics['impact_pos'][2] - impact_metrics['min_z']
            
            # 접촉 지속 시간 = 후퇴 완료(또는 시작) 시간 - 충돌 시작 시간
            if impact_metrics['contact_end_time']:
                contact_dur = impact_metrics['contact_end_time'] - impact_metrics['impact_time']
            else:
                # 만약 후퇴가 끝날 때까지 힘이 안 빠졌다면(드문 경우), 현재 시간으로 대체
                contact_dur = now - impact_metrics['impact_time']

            env_stats = {
                'impact_x': impact_metrics['impact_pos'][0],
                'impact_y': impact_metrics['impact_pos'][1],
                'impact_z': impact_metrics['impact_pos'][2],
                'eff_mass': impact_metrics['eff_mass'],
                'peak_force_xy': impact_metrics['max_f_xy'], # 미끄러짐 지표
                'penetration_depth': pen_depth if pen_depth > 0 else 0.0, # 강성 지표 1
                'contact_duration': contact_dur # 강성/Damping 지표 2
            }
            
            # 두 딕셔너리 병합
            final_stats = {**base_stats, **env_stats}

            return raw_data, final_stats, task_completed # 만약 에러로 못 올라오면, task_completed=False 아니면 contact_duration == -777으로 판단.

    def joint_move(self, target_q):
        print(f"\n!! 목표 관절 자세로 복귀 시작 !! \n {list(target_q)}")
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
    vel = -0.1

    ready_pose = np.array([0.5, 0.0, 0.5])
    impact_pose = np.array([0.5, 0.0, 0.3])

    ready_q = np.array([-0.0567, -0.0665, 0.0532, -1.3806, 0.0038, 1.3141, -0.0028])
    impact_q = np.array([-0.0579, -0.1944, 0.0533, -2.0455, 0.0105, 1.8513, -0.0086])

    striker = ImpactAwareStriker(robot_ip)
    initial_state = striker.robot.read_once()
    initial_q = initial_state.q


    try:
        # striker.move_to_ready(move_position=ready_pose)
        print("Impact pose moving..")
        striker.joint_move(ready_q)
        striker.joint_move(impact_q)

        # striker.move_to_ready(move_position=impact_pose)

        striker.move_to_ready(move_position=impact_pose)
        result_force = striker.execute_strike_cycle(vel)
        print(result_force)

        striker.joint_move(ready_q)

    except Exception as e:
        print(e)

    finally:
        # [권장] 종료 시 다시 활성화
        gc.enable()

if __name__ == "__main__":
    main()
