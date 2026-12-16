#!/bin/bash
# 재실험 블록 1개 실행: 배경음 -> 무접촉 -> 속도 그룹 3개 -> 점검
#
# 사용법:  ./run_block.sh <BLK> <MATERIAL> <BOX_ID> <Z_S> <V1> <V2> <V3>
# 예:      ./run_block.sh blk01 big_rock box_R 0.233 0.2 0.3 0.1
#
#   Z_S       : 이 블록에서 측정한 지면 높이 평균 [m] (run_exp.py --measure_surface 결과)
#   V1 V2 V3  : 속도 그룹 순서 (0.1 0.2 0.3 을 한 번씩)
#   MATERIAL  : big_rock | gravel | sandy. 그 외(rock_in_gravel_box 등)는 data_new/extra/ 아래에 저장
#
# 환경 변수 (필요할 때만):
#   PYTHON     실행할 파이썬 명령 (기본 python3)
#   YAW_DEG    1번 조인트 회전 각도 [deg] (기본 90: 재실험 작업 자세)
#   DATA_ROOT  저장 루트 (기본 <frankaTest 상위>/data_new)
#   MIN_Z      충돌 실험의 하강 깊이 제한 [m] (run_exp.py --min_z). 박스 바닥보다 위로 잡는다. 기본: 끔
#   MAX_ATTEMPTS  속도 그룹 하나에서 허용할 최대 시도 횟수 (run_exp.py --max_attempts). 기본: 제한 없음
#   POST_WAIT  사이클 뒤 녹음을 멈추기 전 대기 시간 [s] (run_exp.py --post_wait). 기본: 1.0 (1차 실험과 동일)

set -u

if [ "$#" -ne 7 ]; then
    sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi

BLK="$1"; MATERIAL="$2"; BOX_ID="$3"; Z_S="$4"
VELS=("$5" "$6" "$7")

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_EXP="$SCRIPT_DIR/run_exp.py"
CHECK_BLOCK="$SCRIPT_DIR/check_block.py"
DATA_ROOT="${DATA_ROOT:-$(dirname "$SCRIPT_DIR")/data_new}"
YAW_DEG="${YAW_DEG:-90}"
MIN_Z="${MIN_Z:-}"
POST_WAIT="${POST_WAIT:-}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-}"
read -r -a PY_CMD <<< "${PYTHON:-python3}"

# 1차 실험과 같은 임계값 (바꾸지 않는다)
FORCE_BASE=2.5
GRAD_SLOPE=130.0
BG_SECONDS=30
NOCONTACT_VEL=0.2
NOCONTACT_SAMPLES=2
SAMPLES=5

# ---- 인자 확인 ----
if ! [[ "$Z_S" =~ ^0\.[0-9]+$ ]]; then
    echo "Z_S 는 미터 단위 소수여야 합니다 (예: 0.233): $Z_S"; exit 1
fi
STOP_Z=$(awk -v z="$Z_S" 'BEGIN { printf "%.4f", z + 0.05 }')
SORTED_VELS=$(printf '%s\n' "${VELS[@]}" | sort | tr '\n' ' ')
if [ "$SORTED_VELS" != "0.1 0.2 0.3 " ]; then
    echo "속도는 0.1 0.2 0.3 을 한 번씩 써야 합니다 (받은 값: ${VELS[*]})"; exit 1
fi

COMMON=(--block "$BLK" --material "$MATERIAL" --box_id "$BOX_ID"
        --force_base "$FORCE_BASE" --grad_slope "$GRAD_SLOPE"
        --yaw_deg "$YAW_DEG" --data_root "$DATA_ROOT")

if [ -n "$POST_WAIT" ]; then
    if ! [[ "$POST_WAIT" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
        echo "POST_WAIT 는 초 단위 숫자여야 합니다: $POST_WAIT"; exit 1
    fi
    COMMON+=(--post_wait "$POST_WAIT")
fi

IMPACT_EXTRA=()
if [ -n "$MIN_Z" ]; then
    if ! [[ "$MIN_Z" =~ ^0\.[0-9]+$ ]] || ! awk -v m="$MIN_Z" -v z="$Z_S" 'BEGIN { exit !(m < z) }'; then
        echo "MIN_Z 는 Z_S($Z_S) 보다 낮은 미터 단위 소수여야 합니다: $MIN_Z"; exit 1
    fi
    IMPACT_EXTRA=(--min_z "$MIN_Z")
fi

if [ -n "$MAX_ATTEMPTS" ]; then
    if ! [[ "$MAX_ATTEMPTS" =~ ^[1-9][0-9]*$ ]] || [ "$MAX_ATTEMPTS" -lt "$SAMPLES" ]; then
        echo "MAX_ATTEMPTS 는 그룹당 샘플 수($SAMPLES) 이상의 정수여야 합니다: $MAX_ATTEMPTS"; exit 1
    fi
    IMPACT_EXTRA+=(--max_attempts "$MAX_ATTEMPTS")
fi

pause() {
    echo
    read -r -p ">>> $1  계속하려면 Enter (중단: Ctrl+C) "
    echo
}

# 한 단계 실행. 실패하면 계속할지 묻는다.
run_step() {
    local title="$1"; shift
    echo "===================================================="
    echo "  [$BLK] $title"
    echo "  \$ ${PY_CMD[*]} run_exp.py $*"
    echo "===================================================="
    "${PY_CMD[@]}" "$RUN_EXP" "$@"
    local code=$?
    if [ $code -ne 0 ]; then
        echo
        echo "!!! [$BLK] '$title' 단계가 종료 코드 $code 로 끝났습니다."
        return $code
    fi
    return 0
}

ask_continue() {
    local answer
    read -r -p ">>> 이 단계를 건너뛰고 다음으로 계속할까요? [y/N] " answer
    [[ "$answer" =~ ^[yY]$ ]]
}

START_TIME=$(date '+%Y-%m-%d %H:%M:%S')
MARKER=$(mktemp)
trap 'rm -f "$MARKER"' EXIT

echo "블록 $BLK | 재질 $MATERIAL | 박스 $BOX_ID | z_s $Z_S (무접촉 stop_z $STOP_Z)"
echo "속도 순서: ${VELS[*]} | yaw ${YAW_DEG} deg | 저장: $DATA_ROOT"
echo "하강 깊이 제한: ${MIN_Z:-없음}"
echo "녹음 꼬리 대기: ${POST_WAIT:-1.0} s | 그룹당 최대 시도: ${MAX_ATTEMPTS:-제한 없음}"
pause "박스 위치, 수위, 하이드로폰을 확인하세요."

# ---- 1. 배경음 ----
run_step "1/5 배경음 ${BG_SECONDS}초 (로봇 정지)" --background "$BG_SECONDS" "${COMMON[@]}" \
    || ask_continue || exit 1
pause "다음: 무접촉 ${NOCONTACT_SAMPLES}회 (로봇이 움직입니다)."

# ---- 2. 무접촉 ----
run_step "2/5 무접촉 -${NOCONTACT_VEL} m/s x ${NOCONTACT_SAMPLES}, stop_z ${STOP_Z}" \
    --nocontact --stop_z "$STOP_Z" --vels "-${NOCONTACT_VEL}" --samples "$NOCONTACT_SAMPLES" \
    --name "NOCONTACT_${BLK}" "${COMMON[@]}"
code=$?
if [ $code -eq 2 ]; then
    echo "!!! 무접촉이어야 하는데 바닥에 닿았습니다. z_s 를 다시 측정한 뒤 블록을 다시 시작하세요."
    exit 2
elif [ $code -ne 0 ]; then
    ask_continue || exit 1
fi

# ---- 3. 속도 그룹 3개 ----
step=3
for V in "${VELS[@]}"; do
    pause "다음: 충돌 -${V} m/s x ${SAMPLES} (로봇이 움직입니다). 박스 상태를 확인하세요."
    run_step "${step}/5 충돌 -${V} m/s x ${SAMPLES}" \
        --vels "-${V}" --samples "$SAMPLES" --name "${BLK}_${MATERIAL}_v${V}" "${COMMON[@]}" "${IMPACT_EXTRA[@]}" \
        || ask_continue || exit 1
    step=$((step + 1))
done

END_TIME=$(date '+%Y-%m-%d %H:%M:%S')

# ---- 4. 점검 ----
echo "===================================================="
echo "  [$BLK] 끝. 시작 $START_TIME / 종료 $END_TIME"
echo "===================================================="
mapfile -t RUN_DIRS < <(find "$DATA_ROOT" -mindepth 2 -maxdepth 3 -type d -newer "$MARKER" \
    \( -name "*_${BLK}_${MATERIAL}_v*" -o -name "*_NOCONTACT_${BLK}" \) | sort)
BG_FILE=$(find "$DATA_ROOT/background" -maxdepth 1 -type f -newer "$MARKER" -name "${BLK}_${MATERIAL}_bg_*.wav" 2>/dev/null | sort | tail -1)

echo "배경음 파일: ${BG_FILE:-없음}"
echo "실험 폴더:"
ATTEMPTS=0; SUCCESS=0; NOCONTACT_NAMES=()
for d in "${RUN_DIRS[@]}"; do
    log="$d/event_timestamps.txt"
    if [ -f "$log" ]; then
        total=$(awk -F, 'NR > 1' "$log" | wc -l)
        ok=$(awk -F, 'NR > 1 && $11 == 1' "$log" | wc -l)
        echo "  ${d#"$DATA_ROOT"/}  (시도 $total, 성공 $ok, 실패 $((total - ok)))"
    else
        total=0; ok=0
        echo "  ${d#"$DATA_ROOT"/}  (로그 없음)"
    fi
    if [[ "$(basename "$d")" == *"_NOCONTACT_${BLK}" ]]; then
        NOCONTACT_NAMES+=("$(basename "$d")")
    else
        ATTEMPTS=$((ATTEMPTS + total)); SUCCESS=$((SUCCESS + ok))
    fi
done

# block_log.csv 에 옮겨 적을 값 (충돌 그룹 3개 합계, 무접촉 제외)
echo
echo "block_log.csv 용:"
echo "  date=${START_TIME%% *}  start_time=${START_TIME##* }  end_time=${END_TIME##* }  z_s_mean=$Z_S"
echo "  bg_file=$(basename "${BG_FILE:-}")"
echo "  nocontact_files=${NOCONTACT_NAMES[*]:-}"
echo "  attempts=$ATTEMPTS  success=$SUCCESS  fail=$((ATTEMPTS - SUCCESS))"

if [ -f "$CHECK_BLOCK" ] && [ "${#RUN_DIRS[@]}" -gt 0 ]; then
    "${PY_CMD[@]}" "$CHECK_BLOCK" "${RUN_DIRS[@]}" \
        || echo "!!! 점검에서 문제가 표시된 샘플이 있습니다. 위 표의 '비고'를 확인하세요."
else
    echo "(check_block.py 가 없거나 실험 폴더가 없어 점검은 건너뜁니다)"
fi
