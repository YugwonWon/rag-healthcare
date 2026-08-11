#!/usr/bin/env bash
# 로그우도 채점으로 6모델 × 3조건을 재측정한다 — 채점 프로토콜 비교.
#
# 문항·프롬프트·시드는 생성 방식(benchmark_korean.py)과 완전히 동일하고 채점만
# 다르다. 따라서 두 결과의 차이는 오직 채점 방식에서 온다.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python

MODELS=(
  "kanana:./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit:finetuning/output/kanana-top16-lora:finetuning/output/kanana-alllayer-lora"
  "gemma4-e2b:mlx-community/gemma-4-e2b-it-4bit:finetuning/output/gemma4-e2b-half-lora:finetuning/output/gemma4-e2b-alllayer-lora"
  "exaone4-1.2b:./finetuning/models_mlx/exaone4-1.2b-4bit:finetuning/output/exaone4-1.2b-half-lora:finetuning/output/exaone4-1.2b-all-lora"
  "qwen3-1.7b:./finetuning/models_mlx/qwen3-1.7b-4bit:finetuning/output/qwen3-1.7b-half-lora:finetuning/output/qwen3-1.7b-all-lora"
  "llama32-3b:./finetuning/models_mlx/llama32-3b-4bit:finetuning/output/llama32-3b-half-lora:finetuning/output/llama32-3b-all-lora"
  "hyperclovax-1.5b:./finetuning/models_mlx/hyperclovax-1.5b-4bit:finetuning/output/hyperclovax-1.5b-half-lora:finetuning/output/hyperclovax-1.5b-all-lora"
)

while pgrep -f "run_seeds|train_mlx_patched|benchmark_korean.py|eval_generation|eval_intent_domain" >/dev/null 2>&1; do
  sleep 120
done
echo "▶ 선행 작업 종료 확인 — 로그우도 채점 시작 $(date '+%m-%d %H:%M:%S')"

run() {  # run <스크립트> <라벨> <모델> [어댑터]
  echo ""
  echo "════════ $1 : $2  ($(date '+%H:%M:%S')) ════════"
  if [ "$1" = "domain" ]; then
    set -- "finetuning/eval_intent_domain.py --scoring loglik --out finetuning/output/intent_domain_loglik" "$2" "$3" "${4:-}"
  else
    set -- "finetuning/benchmark_loglik.py --limit 1000" "$2" "$3" "${4:-}"
  fi
  if [ -n "${4:-}" ]; then
    $PY $1 --model "$3" --adapter "$4" --label "$2"
  else
    $PY $1 --model "$3" --label "$2"
  fi
}

# ① 도메인 평가(387문항)를 먼저 돌린다. 중심 주장을 지탱하는 측정이고 12분이면 끝난다.
for entry in "${MODELS[@]}"; do
  IFS=':' read -r name path half all <<< "$entry"
  run domain "${name}-base" "$path"
  [ -f "$half/adapters.safetensors" ] && run domain "${name}-half" "$path" "$half"
  [ -f "$all/adapters.safetensors" ]  && run domain "${name}-all"  "$path" "$all"
done

# ② 일반 벤치마크(6,897문항). 표준 채점 결과를 병기하기 위한 것이다.
for entry in "${MODELS[@]}"; do
  IFS=':' read -r name path half all <<< "$entry"
  run bench "${name}-base" "$path"
  [ -f "$half/adapters.safetensors" ] && run bench "${name}-half" "$path" "$half"
  [ -f "$all/adapters.safetensors" ]  && run bench "${name}-all"  "$path" "$all"
done

echo ""
echo "🏁 로그우도 채점 전체 완료 $(date '+%m-%d %H:%M:%S')"
