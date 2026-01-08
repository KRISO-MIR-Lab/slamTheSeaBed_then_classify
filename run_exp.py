from autoExperiment import *
import argparse

def main():    
    parser = argparse.ArgumentParser(description="Franka Impact Data Collection")
    parser.add_argument('--vels', type=float, default=-0.1, 
                        help='실험할 속도 리스트 (예: --vels -0.05 -0.1 -0.15)')
    parser.add_argument('--samples', type=int, default=10, 
                        help='속도당 목표 유효 데이터 개수 (n)')
    parser.add_argument('--force_base', type=float, default=3)
    parser.add_argument('--grad_slope', type=float, default=130.0)
    parser.add_argument('--name', type=str, default="Audio_Sync_Test", 
                        help='실험 이름 (폴더명 생성용)')

    args = parser.parse_args()

    os.nice(-20) # 실시간성 확보
    
    config = ExperimentConfig(
        experiment_name=args.name,
        target_velocities=args.vels,
        force_base=args.force_base,
        grad_slope=args.grad_slope
    )
    
    runner = ExperimentRunner(config)
    runner.setup_system()
    runner.run(target_success_count=args.samples)

if __name__ == "__main__":
    main()