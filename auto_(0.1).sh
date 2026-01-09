#!/bin/bash

# 1. 환경 변수 설정 (필요시)
# source /home/pyo/anaconda3/etc/profile.d/conda.sh
# conda activate my_env

# 2. 파이썬 파일 경로
PY_SCRIPT="/home/pyo/project_KROC_2026/frankaTest/run_exp.py"

echo "===================================================="
echo "   STARTING AUTOMATED IMPACT EXPERIMENT SEQUENCES   "
echo "===================================================="

# 자갈 & 돌!!!
# 예시 1: 낮은 속도 그룹 (각 20번 성공할 때까지)
# python3 $PY_SCRIPT --vels -0.1 --samples 10 --force_base 2.5 --grad_slope 130.0 --name "VEL_0_1_grp"

# # 예시 2: 중간 속도 그룹
# python3 $PY_SCRIPT --vels -0.2 --samples 10 --force_base 2.5 --grad_slope 130.0 --name "VEL_0_2_grp"

# # 예시 3: 높은 속도 그룹
# python3 $PY_SCRIPT --vels -0.3 --samples 10 --force_base 2.5 --grad_slope 130.0 --name "VEL_0_3_grp"

# 흙!!!
python3 $PY_SCRIPT --vels -0.1 --samples 10 --force_base 2.5 --grad_slope 130.0 --name "VEL_0_1_grp"

# 예시 2: 중간 속도 그룹
python3 $PY_SCRIPT --vels -0.2 --samples 10 --force_base 2.5 --grad_slope 130.0 --name "VEL_0_2_grp"

# 예시 3: 높은 속도 그룹
python3 $PY_SCRIPT --vels -0.3 --samples 10 --force_base 2.5 --grad_slope 130.0 --name "VEL_0_3_grp"
echo "===================================================="
echo "   ALL EXPERIMENTS COMPLETED SUCCESSFULLY           "
echo "===================================================="