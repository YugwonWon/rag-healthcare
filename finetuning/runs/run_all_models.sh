#!/usr/bin/env bash
# 6개 모델 요인설계 — 요인 B를 '상위 절반(⌈L/2⌉)'으로 통일해 실행한다.
#
# Kanana(32층 → 16)는 이미 정확히 절반으로 측정을 마쳤으므로 다시 돌리지 않는다.
# Gemma-4 E2B는 35층이라 기존 16개가 45.7%였다. 18개(51.4%)로 다시 돌려 기준을 맞춘다.
#
# GPU를 나눠 쓰면 서로 느려지므로 순차 실행한다. 모델당 약 3시간.
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python

echo "▶ 시작 $(date '+%m-%d %H:%M:%S')"

# 이미 끝난 조건은 건너뛴다: Gemma-4는 상위 절반만 새로 필요하다
$PY finetuning/run_factorial.py \
    --repo mlx-community/gemma-4-e2b-it-4bit --label gemma4-e2b --only half

for m in exaone4-1.2b qwen3-1.7b llama32-3b hyperclovax-1.5b; do
  $PY finetuning/run_factorial.py \
      --repo "./finetuning/models_mlx/${m}-4bit" --label "$m"
done

echo ""
echo "🏁 전체 완료 $(date '+%m-%d %H:%M:%S')"
