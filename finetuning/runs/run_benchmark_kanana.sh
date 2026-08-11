#!/usr/bin/env bash
# 1주기(Kanana) 벤치마크 — Gemma-4와 동일한 문항·프롬프트·채점으로 재측정.
#
# Kanana의 LoRA 어댑터는 PEFT 형식이라 MLX에 그대로 올릴 수 없어, 배포에 실제로
# 쓴 GGUF를 ollama 백엔드로 평가한다. 베이스와 파인튜닝본 모두 Q4_K_M으로 양자화가
# 같고, Modelfile의 SYSTEM은 --system ""로 덮어써 프롬프트 차이를 제거한다.
# (kanana-base-raw는 Q6_K라 양자화가 달라 비교 대상에서 제외한다.)
#
# 마지막 실행은 교차 점검용이다 — 같은 모델(gemma4-e2b-counseling)을 ollama로도
# 돌려, MLX↔ollama 런타임/양자화 차이가 얼마나 되는지 수치로 남긴다.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python
LIMIT=${LIMIT:-1000}
OUT=finetuning/output/benchmark_results_gemma4

# Gemma-4 실행이 끝날 때까지 대기(GPU 경합 방지)
while pgrep -f "benchmark_korean.py --model mlx-community" >/dev/null 2>&1; do sleep 30; done
echo "▶ Gemma-4 실행 종료 확인 — Kanana 시작 $(date '+%H:%M:%S')"

run() {  # run <label> <ollama_model>
  echo ""
  echo "════════════════════════════════════════════════"
  echo "▶ $1  ($(date '+%H:%M:%S'))"
  echo "════════════════════════════════════════════════"
  $PY finetuning/benchmark_korean.py --backend ollama --model "$2" --system "" \
      --label "$1" --limit "$LIMIT" --out "$OUT"
}

run "kanana-base"                "kanana-base:latest"
run "kanana-counseling"          "kanana-counseling:latest"
run "gemma4-e2b-counseling-gguf" "gemma4-e2b-counseling-q4:latest"

echo ""
echo "🏁 Kanana·교차점검 완료 $(date '+%H:%M:%S')"
