#!/usr/bin/env bash
# 베이스·상위16개 모델을 문항별 기록이 남는 하네스로 재측정한다.
#
# 최초 측정 때는 집계값만 저장해서, 베이스와 적응본을 대응표본으로 비교하는
# McNemar 검정을 사후에 할 수 없었다. seed·limit·프롬프트·채점이 모두 동일하므로
# 정확도 수치 자체는 재현되어야 하며, 달라지면 비결정성이 있다는 뜻이다.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python
OUT=finetuning/output/benchmark_results_gemma4

run() {  # run <label> [adapter]
  echo ""
  echo "════════════════════════════════════════════════"
  echo "▶ $1  ($(date '+%H:%M:%S'))"
  echo "════════════════════════════════════════════════"
  if [ -n "${2:-}" ]; then
    $PY finetuning/benchmark_korean.py --model mlx-community/gemma-4-e2b-it-4bit \
        --adapter "$2" --label "$1" --limit 1000 --out "$OUT"
  else
    $PY finetuning/benchmark_korean.py --model mlx-community/gemma-4-e2b-it-4bit \
        --label "$1" --limit 1000 --out "$OUT"
  fi
}

run "gemma4-e2b-base"
run "gemma4-e2b-counseling" "finetuning/output/gemma4-e2b-counseling-lora"

echo ""
echo "🏁 재측정 완료 $(date '+%H:%M:%S')"
