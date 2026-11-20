#!/bin/bash
# HJ: 
LOG_FILE="auto_cnu_bench_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# HJ: 
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SKIP_ERR=1
# VLMEvalKit 모델의 profiling CSV 저장 위치 (vlmeval/vlm/*.py 의 VLMEval_PROFILING_DIR)
export VLMEval_PROFILING_DIR=profiling/CNU

MODELS=(    
    # "deepseek_vl2_tiny"
    # "Kosmos2"
    # "paligemma2-3b-mix-448"
    "SmolVLM2"
)

# 모델별 가상환경 경로 매핑
VENV_BASE="/home/etri/users/cwkim/python-virtualenv"
declare -A MODEL_ENVS=(
    ["paligemma2-3b-mix-448"]="$VENV_BASE/paligemma"
    ["Kosmos2"]="$VENV_BASE/Qwen3-VL-Test"
    ["deepseek_vl2_tiny"]="$VENV_BASE/DeepSeek"
    ["SmolVLM2"]="$VENV_BASE/SmolVLM2"
)
DEFAULT_ENV="$VENV_BASE/Qwen3-VL-Test"

DATASET="MME" # "HallusionBench" "OCRBench" "LLaVABench" "MMBench_DEV_EN"
CONFIG_FILE="vlmeval/config.py"

ORDER=("baseline")

declare -A MODES=(
    ["baseline"]="None"
)

mkdir -p outputs profiling/CNU

echo "4개 모델 x Baseline 모드 MME(CNU) 벤치마크 자동화 스크립트"
echo "대상 모델: ${MODELS[*]}"
echo "양자화 모드: ${ORDER[*]}"
echo "============================================================"

for MODEL in "${MODELS[@]}"; do
    # 모델에 맞는 가상환경의 python3 경로 결정
    VENV="${MODEL_ENVS[$MODEL]:-$DEFAULT_ENV}"
    PYTHON="$VENV/bin/python3"

    echo ""
    echo "############################################################"
    echo "[모델 시작] $MODEL"
    echo "[환경]     $VENV"
    echo "############################################################"

    # 지정한 가상환경이 존재하는지 확인
    if [ ! -f "$PYTHON" ]; then
        echo "[오류] 가상환경을 찾을 수 없음: $VENV"
        echo "       해당 모델($MODEL)을 건너뜁니다."
        continue
    fi

    for MODE in "${ORDER[@]}"; do
        QUANT_VAL=${MODES[$MODE]}

        echo ""
        echo "============================================================"
        echo "[MODE 변경] 모델: $MODEL / Step: ${MODE^^} (quant_mode=${QUANT_VAL})"
        echo "============================================================"

        $PYTHON -c "
import sys, re

model = sys.argv[1]
val = sys.argv[2]
file_path = '$CONFIG_FILE'

with open(file_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

in_model_block = False
for i, line in enumerate(lines):
    # 타겟 모델 블록이 시작되었는지 확인
    if f'\"{model}\"' in line or f'\'{model}\'' in line:
        in_model_block = True
    
    # 모델 블록 안에서 quant_mode를 찾으면 치환하고 반복 종료
    if in_model_block and 'quant_mode' in line:
        lines[i] = re.sub(r'quant_mode\s*=\s*[^,\n\r)]+', f'quant_mode={val}', line)
        break
        
    # 모델 블록이 끝나는 괄호 닫기를 만나면 블록 탈출
    if in_model_block and line.strip() in ['),', ')']:
        in_model_block = False

with open(file_path, 'w', encoding='utf-8') as f:
    f.writelines(lines)
" "$MODEL" "$QUANT_VAL"

        echo "config.py의 $MODEL 블록 quant_mode 상태:"
        grep -A 3 -B 1 "\"$MODEL\"" "$CONFIG_FILE" | grep "quant_mode"

        $PYTHON run.py --data "$DATASET" --model "$MODEL" --work-dir outputs/CNU --mode infer

        echo "[DEBUG] Finished: $MODEL / $DATASET / $MODE"

        NEW_FILE="outputs/CNU/${MODEL}_${DATASET}_${MODE}.xlsx"
        FOUND_FILE=$(find outputs/CNU -type f -name "${MODEL}_${DATASET}.xlsx" | head -n 1)

        if [ -f "$FOUND_FILE" ]; then
            mv "$FOUND_FILE" "$NEW_FILE"
            echo "[저장 완료] $NEW_FILE"
        else
            echo "[오류] $MODEL $DATASET $MODE 벤치마크 완료 후 엑셀 파일 없음"
        fi

        # 중간 결과 디렉토리 정리
        rm -rf "outputs/CNU/$MODEL"

        # HJ: CUDA 드라이버 iova 회수 대기 (Jetson Orin unified memory)
        sleep 5
    done
done

echo ""
echo "============================================================"
echo "[종료] 전체 MME(CNU) 벤치마크 완료"
echo "결과 파일 목록:"
find outputs/CNU -type f -name "*_${DATASET}_*.xlsx" | sort
echo "============================================================"
