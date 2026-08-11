#!/usr/bin/env bash
# Kanana 요인설계 재실행 — 베이스 벤치마크는 이미 완료(kanana-mlx-base 67.4%)이므로 생략.
#
# 앞선 실행은 `python -m mlx_lm lora`를 직접 호출해 patch_llama_config가 적용되지 않았고,
# LlamaConfig 검증이 Kanana를 거부해 학습 2건이 즉시 실패했다. 이제 패치를 적용하는
# train_mlx_patched.py 래퍼로 호출한다.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python
OUT=finetuning/output/benchmark_results_gemma4

train() {  # train <config>
  echo ""
  echo "════════ 학습: $1  ($(date '+%H:%M:%S')) ════════"
  $PY finetuning/train_mlx_patched.py --config "$1"
}

bench() {  # bench <label> <adapter>
  echo ""
  echo "════════ 벤치마크: $1  ($(date '+%H:%M:%S')) ════════"
  $PY finetuning/benchmark_korean.py \
      --model ./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit \
      --adapter "$2" --label "$1" --limit 1000 --out "$OUT"
}

# 학습이 실패하면 어댑터가 없어 벤치마크도 무의미하므로 &&로 묶는다.
train finetuning/configs/kanana_top16_config.yaml \
  && bench "kanana-mlx-top16" "finetuning/output/kanana-top16-lora"

train finetuning/configs/kanana_alllayer_config.yaml \
  && bench "kanana-mlx-alllayer" "finetuning/output/kanana-alllayer-lora"

echo ""
echo "🏁 Kanana 요인설계 재실행 완료 $(date '+%H:%M:%S')"
