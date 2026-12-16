import os
import re
import sys
import argparse

NAME_PATTERN = re.compile(r'^[A-Za-z0-9_-]+$')

def build_parser():
    parser = argparse.ArgumentParser(description="Franka Impact Data Collection")
    parser.add_argument('--vels', type=float, default=-0.1, 
                        help='하강 속도 [m/s], 음수 (예: --vels -0.1)')
    parser.add_argument('--samples', type=int, default=10, 
                        help='속도당 목표 유효 데이터 개수 (n)')
    parser.add_argument('--force_base', type=float, default=3)
    parser.add_argument('--grad_slope', type=float, default=130.0)
    parser.add_argument('--name', type=str, default="Audio_Sync_Test", 
                        help='실험 이름 (폴더명 생성용)')

    # 블록 메타데이터 (config.json에 기록)
    parser.add_argument('--block', type=str, default="", help='블록 이름 (예: blk01)')
    parser.add_argument('--material', type=str, default="",
                        help='재질: big_rock | gravel | sandy. 그 외 이름은 <data_root>/extra/<material>/ 에 저장')
    parser.add_argument('--box_id', type=str, default="", help='박스 이름 (예: box_R)')
    parser.add_argument('--note', type=str, default="", help='자유 메모')
    parser.add_argument('--data_root', type=str, default="",
                        help='저장 루트 (기본값: <frankaTest 상위>/data_new)')

    # 하이드로폰
    parser.add_argument('--audio_sr', type=int, default=128000,
                        help='하이드로폰 샘플링 기대값 [Hz]. 실제 값이 다르면 로봇을 움직이기 전에 중단 (0 = 검사 안 함)')

    # 작업 자세
    parser.add_argument('--yaw_deg', type=float, default=0.0,
                        help='1번 조인트를 정면 대비 왼쪽(+)으로 돌린 각도 [deg]. 0 = 1차 실험 자세. '
                             '90 이면 충돌 위치가 베이스 y축 방향(0, 0.5, 0.3)이 되고 무작위 범위도 y축을 따른다')
    parser.add_argument('--skip_pose_check', action='store_true',
                        help='시작 시 1번 조인트가 작업 자세에서 멀어도 중단하지 않는다. '
                             '팔이 크게 돌아가므로 주변이 비어 있는 것을 확인한 경우에만 사용')

    # 무접촉(NOCONTACT) 모드
    parser.add_argument('--nocontact', action='store_true',
                        help='무접촉 모드: --vels 로 하강하다 --stop_z 에서 0.1 m/s 로 후퇴. <data_root>/nocontact/ 에 저장')
    parser.add_argument('--stop_z', type=float, default=None,
                        help='무접촉 모드의 최저 EE 높이 [m] (측정한 지면 높이 z_s + 0.05)')

    # 대기 자세로 이동
    parser.add_argument('--park', action='store_true',
                        help='준비 자세(ready_q, --yaw_deg 반영)로 올라가서 끝낸다. 녹음·기록 없음. '
                             '박스 교체 전이나 실행을 Ctrl+C 로 멈춘 뒤에 쓴다')

    # 시도 횟수 상한
    parser.add_argument('--max_attempts', type=int, default=None,
                        help='한 번의 실행에서 허용할 최대 시도 횟수. 넘으면 멈추고 종료 코드 3. 기본: 제한 없음')

    # 녹음 꼬리 길이
    parser.add_argument('--post_wait', type=float, default=1.0,
                        help='사이클이 끝난 뒤 녹음을 멈추기 전까지 기다리는 시간 [s] (기본 1.0 = 1차 실험과 동일). '
                             '녹음이 충돌 직후에 끝나는 파일이 나오면 3.0 정도로 늘린다. 로봇 동작은 바뀌지 않는다')

    # 하강 깊이 제한 (충돌 실험용 안전장치)
    parser.add_argument('--min_z', type=float, default=None,
                        help='충돌 실험의 하강 깊이 제한 [m]: 충돌 감지 없이 EE 가 이 높이까지 내려오면 '
                             '감속해 후퇴하고 실패(depth_limit)로 기록. 박스 바닥보다 위로 잡는다. '
                             '--measure_surface 에도 쓸 수 있다 (그 지점은 측정 실패로 처리). 기본: 끔')

    # 지면 높이 측정 모드
    parser.add_argument('--measure_surface', action='store_true',
                        help='지면 높이 측정: x = 0.44, 0.50, 0.55 에서 -0.05 m/s 로 내려가 감지된 z 를 '
                             '<data_root>/surface_log.csv 에 추가 (녹음 없음, --block/--material 필요)')

    # 배경음 녹음 모드
    parser.add_argument('--background', type=float, default=None, metavar='SEC',
                        help='배경음 녹음: 로봇은 움직이지 않고 하이드로폰만 SEC 초 녹음해 '
                             '<data_root>/background/<block>_<material>_bg_<timestamp>.wav 로 저장 '
                             '(--block/--material 필요)')
    return parser

def check_args(parser, args):
    """하드웨어에 연결하기 전에 인자를 확인한다."""
    for key in ('block', 'material', 'box_id'):
        value = getattr(args, key)
        if value and not NAME_PATTERN.match(value):
            parser.error(f"--{key} 는 영문/숫자/_/- 만 쓸 수 있습니다: {value!r}")
    # --name 은 폴더명에 그대로 들어간다 (예: blk01_big_rock_v0.2 처럼 점은 허용)
    if not re.match(r'^[A-Za-z0-9_.-]+$', args.name) or '..' in args.name:
        parser.error(f"--name 은 영문/숫자/_/-/. 만 쓸 수 있습니다: {args.name!r}")
    if not (-0.5 <= args.vels < 0):
        parser.error(f"--vels 는 음수(하강)이고 0.5 m/s 이하여야 합니다: {args.vels}")
    if abs(args.yaw_deg) > 150:
        parser.error(f"--yaw_deg 는 -150 ~ 150 범위여야 합니다 (1번 조인트 한계): {args.yaw_deg}")
    if args.samples < 1:
        parser.error("--samples 는 1 이상이어야 합니다")
    is_background = args.background is not None
    if sum([args.nocontact, args.measure_surface, is_background, args.park]) > 1:
        parser.error("--nocontact, --measure_surface, --background, --park 는 한 번에 하나만 쓸 수 있습니다")
    if args.park:
        args.material = args.material or "park"
    if (args.measure_surface or is_background) and not (args.block and args.material):
        parser.error("--measure_surface / --background 에는 --block 과 --material 이 필요합니다")
    if is_background and args.background <= 0:
        parser.error("--background 는 0 보다 큰 초 단위 값이어야 합니다")
    if args.nocontact:
        if args.stop_z is None:
            parser.error("--nocontact 에는 --stop_z 가 필요합니다")
        if not args.material:
            args.material = "nocontact"
    elif args.stop_z is not None:
        parser.error("--stop_z 는 --nocontact 와 함께만 씁니다")
    if args.max_attempts is not None and args.max_attempts < 1:
        parser.error(f"--max_attempts 는 1 이상이어야 합니다: {args.max_attempts}")
    if not (1.0 <= args.post_wait <= 10.0):
        parser.error(f"--post_wait 는 1.0 ~ 10.0 초 사이여야 합니다: {args.post_wait}")
    if args.min_z is not None and (args.nocontact or is_background or args.park):
        parser.error("--min_z 는 충돌 실험과 지면 높이 측정에서만 씁니다")
    if not args.material:
        parser.error("--material 이 필요합니다 (big_rock | gravel | sandy)")

def main():    
    parser = build_parser()
    args = parser.parse_args()
    check_args(parser, args)

    # 로봇/하이드로폰 라이브러리는 인자 확인 뒤에 불러온다
    from autoExperiment import (ExperimentConfig, ExperimentRunner, MATERIALS,
                                measure_surface, record_background, park)
    if args.nocontact:
        start_z = float(ExperimentConfig.impact_pos[2])
        if not (0.0 < args.stop_z < start_z):
            parser.error(f"--stop_z 는 0 과 시작 높이 {start_z} m 사이여야 합니다: {args.stop_z}")
    if args.min_z is not None:
        start_z = float(ExperimentConfig.impact_pos[2])
        if not (0.0 < args.min_z < start_z):
            parser.error(f"--min_z 는 0 과 시작 높이 {start_z} m 사이여야 합니다: {args.min_z}")
    if args.nocontact:
        pass
    elif args.material not in MATERIALS and not (args.measure_surface or args.background is not None or args.park):
        print(f"[Info] material '{args.material}' 은 {MATERIALS} 가 아니므로 extra/ 아래에 저장합니다.")

    config = ExperimentConfig(
        experiment_name=args.name,
        target_velocities=args.vels,
        force_base=args.force_base,
        grad_slope=args.grad_slope,
        block=args.block,
        material=args.material,
        box_id=args.box_id,
        note=args.note,
        data_root=os.path.abspath(args.data_root) if args.data_root else "",
        mode="nocontact" if args.nocontact else "impact",
        stop_z=args.stop_z,
        min_z=args.min_z,
        post_wait_s=args.post_wait,
        max_attempts=args.max_attempts,
        base_yaw_deg=args.yaw_deg,
        audio_sample_rate=args.audio_sr,
        skip_pose_check=args.skip_pose_check,
    )

    if args.background is not None:
        # 로봇을 쓰지 않으므로 실시간 우선순위도 필요 없다
        saved = record_background(config, args.background)
        sys.exit(0 if saved else 1)

    os.nice(-20) # 실시간성 확보

    if args.park:
        park(config)
        sys.exit(0)

    if args.measure_surface:
        z_list = measure_surface(config)
        sys.exit(0 if len(z_list) == 3 else 1)

    runner = ExperimentRunner(config)
    print(f"[Info] Saving to: {runner.base_dir}")
    runner.setup_system()
    ok = runner.run(target_success_count=args.samples)
    if not ok:
        sys.exit(3 if getattr(runner, "abort_reason", "") == "max_attempts" else 2)

if __name__ == "__main__":
    main()
