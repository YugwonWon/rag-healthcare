#!/usr/bin/env bash
# 도메인 평가 18조건을 로그우도로 재실행하되 선택지별 연속 점수를 남긴다.
#
# 왜 다시 도는가: 기존 실행은 argmax만 저장하여 조건마다 작동점이 하나씩만
# 관측되었고, 그 때문에 판별 능력의 변화와 판정 문턱의 이동을 구별할 수 없었다.
# 선택지 로짓을 남기면 ROC·PR·보정 곡선을 사후에 산출할 수 있다.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python
OUT=finetuning/output/intent_domain_scores

MODELS=(
  "kanana:./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit:finetuning/output/kanana-top16-lora:finetuning/output/kanana-alllayer-lora"
  "gemma4-e2b:mlx-community/gemma-4-e2b-it-4bit:finetuning/output/gemma4-e2b-half-lora:finetuning/output/gemma4-e2b-alllayer-lora"
  "exaone4-1.2b:./finetuning/models_mlx/exaone4-1.2b-4bit:finetuning/output/exaone4-1.2b-half-lora:finetuning/output/exaone4-1.2b-all-lora"
  "qwen3-1.7b:./finetuning/models_mlx/qwen3-1.7b-4bit:finetuning/output/qwen3-1.7b-half-lora:finetuning/output/qwen3-1.7b-all-lora"
  "llama32-3b:./finetuning/models_mlx/llama32-3b-4bit:finetuning/output/llama32-3b-half-lora:finetuning/output/llama32-3b-all-lora"
  "hyperclovax-1.5b:./finetuning/models_mlx/hyperclovax-1.5b-4bit:finetuning/output/hyperclovax-1.5b-half-lora:finetuning/output/hyperclovax-1.5b-all-lora"
)

run() {  # run <라벨> <모델> [어댑터]
  local label=$1 model=$2 adapter=${3:-}
  if [ -f "$ROOT_OUT/$label.json" ]; then echo "↷ 완료됨, 건너뜀: $label"; return; fi
  echo ""
  echo "════════ $label  ($(date '+%H:%M:%S')) ════════"
  if [ -n "$adapter" ]; then
    $PY finetuning/eval_intent_domain.py --model "$model" --adapter "$adapter" \
        --label "$label" --scoring loglik --out "$OUT"
  else
    $PY finetuning/eval_intent_domain.py --model "$model" \
        --label "$label" --scoring loglik --out "$OUT"
  fi
}
ROOT_OUT=$OUT

for entry in "${MODELS[@]}"; do
  IFS=':' read -r name path half all <<< "$entry"
  run "${name}-base" "$path"
  [ -f "$half/adapters.safetensors" ] && run "${name}-half" "$path" "$half" \
    || echo "⚠ 어댑터 없음, 건너뜀: $half"
  [ -f "$all/adapters.safetensors" ] && run "${name}-all" "$path" "$all" \
    || echo "⚠ 어댑터 없음, 건너뜀: $all"
done

echo ""
echo "🏁 점수 덤프 완료 $(date '+%m-%d %H:%M:%S')"
