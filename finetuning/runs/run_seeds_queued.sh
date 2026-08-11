#!/usr/bin/env bash
# 시드 반복 — 도메인 평가가 끝난 뒤 이어서 돌린다.
#
# 왜: 각 조건을 시드 하나로 한 번씩만 학습시켰기 때문에, EXAONE에서 상위 절반
# (-1.00pp)이 전체 레이어(-0.30pp)보다 더 무너지는 비단조 결과가 실제 기제인지
# 학습 변동인지 판단할 근거가 없다(위험 R3). 같은 조건을 시드만 바꿔 반복하면
# "±1pp가 잡음인가"에 답할 수 있다.
#
# 대상 두 모델을 고른 이유
#   EXAONE  비단조가 관찰된 당사자
#   Kanana  상위 절반이 p=.068로 유의 경계에 걸려 있어, 변동 폭을 알면 해석이 달라진다
set -uo pipefail
cd "$(dirname "$0")/../.."

PY=finetuning/.venv-mlx/bin/python

while pgrep -f "eval_generation.py|eval_intent_domain.py|benchmark_korean.py|train_mlx_patched" >/dev/null 2>&1; do
  sleep 120
done
echo "▶ 선행 작업 종료 확인 — 시드 반복 시작 $(date '+%m-%d %H:%M:%S')"

$PY finetuning/run_seeds.py \
    --label exaone4-1.2b --model ./finetuning/models_mlx/exaone4-1.2b-4bit \
    --layers 15 --seeds 101 202 303

$PY finetuning/run_seeds.py \
    --label kanana --model ./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit \
    --layers 16 --seeds 101 202 303

echo ""
echo "🏁 시드 반복 전체 완료 $(date '+%m-%d %H:%M:%S')"
