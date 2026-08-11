#!/usr/bin/env bash
# 도메인 평가 일괄 실행 — 6모델 × 3조건 × 2종
#
#   ① 생성 품질(eval_generation.py)
#        적응된 모델이 우리 시스템에서 실제로 하는 일. 유일한 직접 측정이다.
#   ② 반사실 의도·응급 분류(eval_intent_domain.py)
#        우리 시스템은 이 판정을 규칙·임베딩으로 하므로 적응과 무관하다.
#        여기서 재는 것은 "만약 모델에 맡겼다면"이며, 아키텍처 결정의 근거가 된다.
#
# 선행 벤치마크가 GPU를 쓰고 있으면 끝날 때까지 기다린다.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python

# 표시이름:MLX경로:상위절반어댑터:전체어댑터
MODELS=(
  "kanana:./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit:finetuning/output/kanana-top16-lora:finetuning/output/kanana-alllayer-lora"
  "gemma4-e2b:mlx-community/gemma-4-e2b-it-4bit:finetuning/output/gemma4-e2b-half-lora:finetuning/output/gemma4-e2b-alllayer-lora"
  "exaone4-1.2b:./finetuning/models_mlx/exaone4-1.2b-4bit:finetuning/output/exaone4-1.2b-half-lora:finetuning/output/exaone4-1.2b-all-lora"
  "qwen3-1.7b:./finetuning/models_mlx/qwen3-1.7b-4bit:finetuning/output/qwen3-1.7b-half-lora:finetuning/output/qwen3-1.7b-all-lora"
  "llama32-3b:./finetuning/models_mlx/llama32-3b-4bit:finetuning/output/llama32-3b-half-lora:finetuning/output/llama32-3b-all-lora"
  "hyperclovax-1.5b:./finetuning/models_mlx/hyperclovax-1.5b-4bit:finetuning/output/hyperclovax-1.5b-half-lora:finetuning/output/hyperclovax-1.5b-all-lora"
)

while pgrep -f "benchmark_korean.py|mlx_lm lora|train_mlx_patched" >/dev/null 2>&1; do
  sleep 60
done
echo "▶ 선행 작업 종료 확인 — 도메인 평가 시작 $(date '+%m-%d %H:%M:%S')"

run() {  # run <스크립트> <라벨> <모델> [어댑터]
  local script=$1 label=$2 model=$3 adapter=${4:-}
  echo ""
  echo "════════ $script : $label  ($(date '+%H:%M:%S')) ════════"
  if [ -n "$adapter" ]; then
    $PY "finetuning/$script" --model "$model" --adapter "$adapter" --label "$label"
  else
    $PY "finetuning/$script" --model "$model" --label "$label"
  fi
}

for entry in "${MODELS[@]}"; do
  IFS=':' read -r name path half all <<< "$entry"
  for script in eval_generation.py eval_intent_domain.py; do
    run "$script" "${name}-base" "$path"
    [ -f "$half/adapters.safetensors" ] && run "$script" "${name}-half" "$path" "$half" \
      || echo "⚠ 어댑터 없음, 건너뜀: $half"
    [ -f "$all/adapters.safetensors" ] && run "$script" "${name}-all" "$path" "$all" \
      || echo "⚠ 어댑터 없음, 건너뜀: $all"
  done
done

echo ""
echo "🏁 도메인 평가 전체 완료 $(date '+%m-%d %H:%M:%S')"
