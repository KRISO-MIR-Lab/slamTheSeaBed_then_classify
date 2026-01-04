import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(current_dir, "python"))

from python.knockKnock import StrikeManager
from python.knock_impulse_aware import *
import time

def main():
    # 1. 실시간 우선순위 설정 (지연 방지)
    os.nice(-20)

    robot_ip = "172.16.0.2"

    fig_dir = os.path.join('figs', 'force_analysis_result.png')
    csv_dir = os.path.join('csvs', 'force_analysis_result.csv')

    # 2. 실험 매니저 초기화
    # sm = StrikeManager(f_threshold=5.0, f_grad_thres=300.0, accel=1.5)
    striker = ImpactAwareStriker(robot_ip)

    # 3. 실험 변수 설정: 하강 속도 범위 (-0.05 ~ -0.45 m/s)
    target_velocities = np.arange(-0.05, -0.45, -0.05)

    # 데이터 저장용 리스트
    experiment_data = []

    initial_state = striker.robot.read_once()
    initial_q = initial_state.q

    print(f"{'Velocity':>10} | {'Peak Force':>12} | {'Std Dev':>10}")
    print("-" * 40)

    try:
        for v in target_velocities:
            # A. 준비 자세로 이동 (매 타격 전 초기화)
            # sm.move_to_ready()
            striker.move_to_ready()
            time.sleep(1.0) # 잔여 진동 대기

            base_vel = 0.05
            ratio = abs(v) / base_vel

            # 예시 공식: 속도 비율에 따라 선형 증가
            threshold_force = 4.0 + (ratio - 1.0) * 2.0
            threshold_grad = 300.0 * ratio + 0.0

            print(f"Computed Thresholds -> F: {threshold_force:.1f}, Grad: {threshold_grad:.1f}")

            # B. 타격 실행 및 통계 데이터 획득 (Dict 반환)
            # execute_strike 내부에서 Gradient 및 Force Threshold 로직이 수행됨
            # stats = sm.execute_strike(v)
            stats = striker.execute_strike_cycle(v, f_threshold=threshold_force, f_grad_limit=threshold_grad)

            # C. 데이터 기록
            record = {
                'target_velocity': abs(v),
                'peak_force': stats['peak_force'],
                'mean_force': stats['mean_force'],
                'median_force': stats['median_force'],
                'std_force': stats['std_force'],
                'min_force': stats['min_force']
            }
            experiment_data.append(record)

            print(f"{abs(v):>10.2f} | {stats['peak_force']:>12.2f} N | {stats['std_force']:>10.2f}")

            # 안전 장치: 힘이 과도하게 크면 중단
            if stats['peak_force'] > 100.0:
                print("!!! WARNING: Force limit exceeded. Stopping experiment. !!!")
                break

    except Exception as e:
        print(f"\n[Error] 실험 중단: {e}")

    finally:
        striker.return_to_initial(initial_q)

        # 4. 데이터 저장 및 시각화 (에러가 나도 실행됨)
        if experiment_data:
            analyze_and_visualize(experiment_data, fig_dir)

            # CSV 저장
            df = pd.DataFrame(experiment_data)
            df.to_csv(csv_dir, index=False)
            print(f"\n데이터가 '{csv_dir}'로 저장되었습니다.")

def analyze_and_visualize(data, save_dir):
    """수집된 데이터를 바탕으로 핵심 분석 그래프 3종을 그립니다."""
    df = pd.DataFrame(data)

    # Numpy 배열 변환 (Matplotlib 호환성)
    velocities = df['target_velocity'].values
    peaks = df['peak_force'].values
    means = df['mean_force'].values
    stds = df['std_force'].values

    # 캔버스 설정 (3개의 서브플롯)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle('Impact Analysis: Velocity vs Force Sensor Stats', fontsize=16)

    # [Graph 1] 속도 vs 최대 충격력 (Peak Force)
    # 목적: Gradient/Threshold 방식이 고속에서도 일정한 타격을 유지하는지 확인
    # 이상적 결과: 속도가 빨라져도 힘이 선형적으로 급증하지 않고 일정 수준에서 제어되어야 함
    axes[0].plot(velocities, peaks, 'r-o', label='Peak Force')
    axes[0].set_title('Velocity vs Peak Force')
    axes[0].set_xlabel('Impact Velocity (m/s)')
    axes[0].set_ylabel('Force (N)')
    axes[0].grid(True, linestyle='--')
    axes[0].legend()

    # [Graph 2] 속도 vs 힘의 분산 (Standard Deviation)
    # 목적: 타격 과정에서의 데이터 노이즈 및 진동 수준 파악
    # 해석: 값이 클수록 충돌 시 진동이 심하거나 불안정함을 의미
    axes[1].plot(velocities, stds, 'b-s', label='Std Dev')
    axes[1].set_title('Stability: Velocity vs Force Std Dev')
    axes[1].set_xlabel('Impact Velocity (m/s)')
    axes[1].set_ylabel('Standard Deviation (N)')
    axes[1].grid(True, linestyle='--')
    axes[1].legend()

    # [Graph 3] 평균 vs 중앙값 비교 (Mean vs Median)
    # 목적: 센서 데이터의 편향(Bias) 및 스파이크(Spike) 영향 분석
    # 해석: Mean과 Median 차이가 크다면 순간적인 튀는 값(Outlier)이 많다는 뜻
    axes[2].plot(velocities, means, 'g--', label='Mean')
    axes[2].plot(velocities, df['median_force'].values, 'k-', alpha=0.6, label='Median')
    axes[2].set_title('Signal Quality: Mean vs Median')
    axes[2].set_xlabel('Impact Velocity (m/s)')
    axes[2].set_ylabel('Force (N)')
    axes[2].grid(True, linestyle='--')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_dir)
    print(f"분석 그래프가 '{save_dir}'로 저장되었습니다.")
    plt.show()

if __name__ == "__main__":
    main()