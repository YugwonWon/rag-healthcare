#!/usr/bin/env bash
# Gemma-4 적응 사이클 벤치마크 (논문 표 [119]용)
#
# 베이스와 파인튜닝본을 같은 런타임(MLX)·같은 양자화(4bit)에서 돌리고
# LoRA 어댑터 유무만 차이나게 한다. 모든 모델이 같은 seed 표본을 평가한다.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python
LIMIT=${LIMIT:-1000}
OUT=finetuning/output/benchmark_results_gemma4
mkdir -p "$OUT"

run() {  # run <label> <mlx_model> [adapter]
  echo ""
  echo "════════════════════════════════════════════════"
  echo "▶ $1  ($(date '+%H:%M:%S'))"
  echo "════════════════════════════════════════════════"
  if [ -n "${3:-}" ]; then
    $PY finetuning/benchmark_korean.py --model "$2" --adapter "$3" \
        --label "$1" --limit "$LIMIT" --out "$OUT"
  else
    $PY finetuning/benchmark_korean.py --model "$2" \
        --label "$1" --limit "$LIMIT" --out "$OUT"
  fi
}

run "gemma4-e2b-base"       "mlx-community/gemma-4-e2b-it-4bit"
run "gemma4-e2b-counseling" "mlx-community/gemma-4-e2b-it-4bit" "finetuning/output/gemma4-e2b-counseling-lora"
run "gemma4-e4b-base"       "mlx-community/gemma-4-e4b-it-4bit"
run "gemma4-e4b-counseling" "mlx-community/gemma-4-e4b-it-4bit" "finetuning/output/gemma4-counseling-lora"

echo ""
echo "🏁 전체 완료 $(date '+%H:%M:%S')"
