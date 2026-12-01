#!/bin/bash
# HJ: 
LOG_FILE="auto_mmbench_bench_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

# HJ: Jetson Orin unified memory 환경에서 expandable_segments 비활성화
# (활성화 시 IOVA 주소 파편화로 CUDA driver OOM 유발 가능)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
export SKIP_ERR=1

MODELS=(
    #"llava-onevision-qwen2-0.5b-si-hf"
    "Qwen3-VL-2B-Instruct"
    #"paligemma2-3b-mix-448" # 224
    #"Kosmos2"
    #"deepseek_vl2_tiny"
)

# 모델별 가상환경 Python 경로 (미지정 시 현재 환경의 python3 사용)
#VENV_BASE="/home/etri/user/hjshin/python-virtualenv"
#declare -A MODEL_PYTHON=(
#    ["paligemma2-3b-mix-448"]="$VENV_BASE/vlmeval-paligemma/bin/python3"
#    ["Kosmos2"]="$VENV_BASE/vlmeval/bin/python3"
#    ["Qwen3-VL-2B-Instruct"]="$VENV_BASE/vlmeval/bin/python3"
#    ["deepseek_vl2_tiny"]="$VENV_BASE/DeepSeek/bin/python3"
#    ["llava-onevision-qwen2-0.5b-si-hf"]="$VENV_BASE/vlmeval-llava/bin/python3"
#)

VENV_BASE="/home/etri/cwkim/python-virtualenv"

declare -A MODEL_PYTHON=(
    ["Qwen3-VL-2B-Instruct"]="$VENV_BASE/torch-test/bin/python3"
)

DATASET="MMBench_DEV_EN" # "HallusionBench" "OCRBench" "LLaVABench" "MMBench_DEV_EN"
CONFIG_FILE="vlmeval/config.py"

ORDER=("hyp1" "hyp2" "hyp3" "hyp4" "hyp5" "baseline") #"hyp1" "hyp2" "hyp3" "hyp4" "hyp5" "baseline"
#ORDER=("baseline")

declare -A MODES=(
    ["baseline"]="None"
    ["hyp1"]="'llm_int4'"
    ["hyp2"]="'proj_int8'"
    ["hyp3"]="'proj_int8_llm_int4'"
    ["hyp4"]="'vision_int8'"
    ["hyp5"]="'vision_int8_llm_int4'"
)

mkdir -p outputs

# 모델별 Python 환경 사전 점검
ensure_python_prereqs() {
    local py_bin="$1"
    # clip 패키지가 pkg_resources에 의존하므로, 없으면 setuptools<81로 보완
    "$py_bin" -c "import pkg_resources" >/dev/null 2>&1
    if [ $? -ne 0 ]; then
        echo "[복구] $py_bin 환경에 pkg_resources 없음 -> setuptools<81 설치"
        "$py_bin" -m pip install --force-reinstall "setuptools<81"
    fi
}

echo "5개 모델 x 6개 양자화 모드 MME 벤치마크 자동화 스크립트"
echo "대상 모델: ${MODELS[*]}"
echo "양자화 모드: ${ORDER[*]}"
echo "============================================================"

for MODEL in "${MODELS[@]}"; do
    echo ""
    echo "############################################################"
    echo "[모델 시작] $MODEL"
    echo "############################################################"

    # 모델별 Python 인터프리터 결정
    PYTHON="${MODEL_PYTHON[$MODEL]:-python3}"
    echo "[환경] 사용 Python: $PYTHON"
    ensure_python_prereqs "$PYTHON"

    for MODE in "${ORDER[@]}"; do
        QUANT_VAL=${MODES[$MODE]}

        echo ""
        echo "============================================================"
        echo "[MODE 변경] 모델: $MODEL / Step: ${MODE^^} (quant_mode=${QUANT_VAL})"
        echo "============================================================"

        "$PYTHON" -c "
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

        "$PYTHON" run.py --data "$DATASET" --model "$MODEL" --work-dir outputs --mode infer

        echo "[DEBUG] Finished: $MODEL / $DATASET / $MODE"

        NEW_FILE="outputs/${MODEL}_${DATASET}_${MODE}.xlsx"
        FOUND_FILE=$(find outputs -type f -name "${MODEL}_${DATASET}.xlsx" | head -n 1)

        if [ -f "$FOUND_FILE" ]; then
            mv "$FOUND_FILE" "$NEW_FILE"
            echo "[저장 완료] $NEW_FILE"
        else
            echo "[오류] $MODEL $DATASET $MODE 벤치마크 완료 후 엑셀 파일 없음"
        fi

        # 중간 결과 디렉토리 정리
        # rm -rf "outputs/$MODEL"

        # HJ: CUDA 드라이버 iova 회수 대기 (Jetson Orin unified memory)
        sleep 5
    done
done

echo ""
echo "============================================================"
echo "[종료] 전체 MME 벤치마크 완료"
echo "결과 파일 목록:"
find outputs -type f -name "*_${DATASET}_*.xlsx" | sort
echo "============================================================"
