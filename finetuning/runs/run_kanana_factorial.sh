#!/usr/bin/env bash
# 요인설계 나머지 절반 — Kanana 2.1B × {전체 레이어, 상위 16개}
#
# Gemma-4 E2B와 데이터·lr·rank·dropout·scale·batch·iters·seed·양자화(MLX 4bit)를
# 모두 일치시켰으므로, 두 모델에서 레이어 범위 효과를 같은 조건으로 비교할 수 있다.
#
# GPU 경합을 피해 앞선 벤치마크가 끝난 뒤 시작한다.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python
OUT=finetuning/output/benchmark_results_gemma4

while pgrep -f "benchmark_korean.py" >/dev/null 2>&1; do sleep 30; done
echo "▶ 선행 벤치마크 종료 확인 — Kanana 요인설계 시작 $(date '+%H:%M:%S')"

train() {  # train <config>
  echo ""
  echo "════════ 학습: $1  ($(date '+%H:%M:%S')) ════════"
  # `python -m mlx_lm lora`로 직접 부르면 LlamaConfig 검증 패치가 적용되지 않아
  # Kanana가 로드 단계에서 거부된다. 패치를 먼저 거는 래퍼로 호출한다.
  $PY finetuning/train_mlx_patched.py --config "$1" || return 1
}

bench() {  # bench <label> [adapter]
  echo ""
  echo "════════ 벤치마크: $1  ($(date '+%H:%M:%S')) ════════"
  if [ -n "${2:-}" ]; then
    $PY finetuning/benchmark_korean.py \
        --model ./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit \
        --adapter "$2" --label "$1" --limit 1000 --out "$OUT"
  else
    $PY finetuning/benchmark_korean.py \
        --model ./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit \
        --label "$1" --limit 1000 --out "$OUT"
  fi
}

# 학습이 실패하면 어댑터가 없어 뒤따르는 벤치마크도 무의미하므로 &&로 묶는다.
bench "kanana-mlx-base"

train finetuning/configs/kanana_top16_config.yaml \
  && bench "kanana-mlx-top16" "finetuning/output/kanana-top16-lora"

train finetuning/configs/kanana_alllayer_config.yaml \
  && bench "kanana-mlx-alllayer" "finetuning/output/kanana-alllayer-lora"

echo ""
echo "🏁 Kanana 요인설계 완료 $(date '+%H:%M:%S')"
