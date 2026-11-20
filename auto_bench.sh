#!/bin/bash

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export SKIP_ERR=1

MODEL="Qwen3-VL-2B-Instruct"
CONFIG_FILE="vlmeval/config.py"

#DATASETS=("OCRBench" "LLaVABench" "MMBench_DEV_EN") # "HallusionBench" "MME"
DATASETS=("MME")	
ORDER=("baseline" "hyp1" "hyp2" "hyp3" "hyp4" "hyp5")

declare -A MODES=(
    ["baseline"]="None"
    ["hyp1"]="'llm_int4'"
    ["hyp2"]="'proj_int8'"
    ["hyp3"]="'proj_int8_llm_int4'"
    ["hyp4"]="'vision_int8'"
    ["hyp5"]="'vision_int8_llm_int4'"
)

mkdir -p outputs

echo "[$MODEL] 5개 데이터셋 x 6개 양자화 자동화 스크립트"

for MODE in "${ORDER[@]}"; do
    QUANT_VAL=${MODES[$MODE]}

    echo "============================================================"
    echo "[MODE 변경] Step: ${MODE^^} (quant_mode=${QUANT_VAL}) 설정"
    echo "============================================================"

    # 파이썬 인라인 스크립트를 사용해 config.py의 줄바꿈(Multi-line) 구조를 탐색 후 수정
    python3 -c "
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
        # quant_mode=... 부분을 새로운 값으로 정확히 치환 (콤마 등 유지)
        lines[i] = re.sub(r'quant_mode\s*=\s*[^,\n\r)]+', f'quant_mode={val}', line)
        break
        
    # 모델 블록이 끝나는 괄호 닫기를 만나면 블록 탈출
    if in_model_block and line.strip() in ['),', ')']:
        in_model_block = False

with open(file_path, 'w', encoding='utf-8') as f:
    f.writelines(lines)
" "$MODEL" "$QUANT_VAL"

    # 수정 확인 코드
    echo "config.py의 $MODEL 블록 quant_mode 상태:"
    grep -A 3 -B 1 "\"$MODEL\"" "$CONFIG_FILE" | grep "quant_mode"

    for DATA in "${DATASETS[@]}"; do
        echo "[$MODE] 데이터셋: $DATA 실행"
        
        python3 run.py --data "$DATA" --model "$MODEL" --work-dir outputs --mode infer

        echo "[DEBUG] Finished: $DATA"

	NEW_FILE="outputs/${MODEL}_${DATA}_${MODE}.xlsx"

	FOUND_FILE=$(find outputs -type f -name "${MODEL}_${DATA}.xlsx" | head -n 1)

        if [ -f "$FOUND_FILE" ]; then
            mv "$FOUND_FILE" "$NEW_FILE"
            echo "[저장 완료] $NEW_FILE"
        else
            echo "[오류] $DATA 벤치마크 완료 후 엑셀 파일 없음"
        fi
    done
    
    # 남은 파일 삭제
    rm -rf "outputs/$MODEL"
done

echo "[종료] 벤치마크 완료"
