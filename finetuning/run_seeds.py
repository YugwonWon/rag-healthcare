"""한 모델의 두 조건을 여러 시드로 반복해 학습 변동 범위를 잰다.

왜 필요한가: 본 실험은 각 조건을 시드 하나로 한 번씩만 학습시켰다. 그 결과
EXAONE 4.0에서 상위 절반(-1.00pp)이 전체 레이어(-0.30pp)보다 더 무너지는 비단조
결과가 나왔는데, 이것이 실제 기제인지 학습 변동인지 판단할 근거가 없다.
같은 조건을 시드만 바꿔 반복하면 "±1pp가 잡음인가"에 답할 수 있다.

Dietterich(1998)는 학습을 열 번 실행할 수 있으면 5×2cv t 검정을 권하지만,
여기서는 각 시드의 벤치마크 점수 분포(표준편차와 범위)를 제시하는 것으로 충분하다.
McNemar는 단일 실행 비교에 그대로 두고, 변동 범위는 별도로 보고한다.

사용법:
  python finetuning/run_seeds.py --label kanana-mlx --model ./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit \
      --layers 16 --seeds 101 202 303
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "finetuning/.venv-mlx/bin/python")
OUT = "finetuning/output/benchmark_results_seeds"

CONFIG = """# 자동 생성 — {label} × {scope} × seed {seed}
# 시드 외의 모든 값은 본 실험(configs/auto)과 동일하다.
model: {model}
train: true
data: ./finetuning/data_gemma4/mlx

fine_tune_type: lora
num_layers: {num_layers}
lora_parameters:
  rank: 8
  dropout: 0.15
  scale: 16.0

batch_size: 2
grad_accumulation_steps: 4
iters: 90
learning_rate: 1.0e-5
max_seq_length: 1024

steps_per_report: 15
steps_per_eval: 45
val_batches: -1
save_every: 90

adapter_path: {adapter}
seed: {seed}
"""


def run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="모델 짧은 이름")
    ap.add_argument("--model", required=True, help="MLX 모델 경로")
    ap.add_argument("--layers", type=int, required=True,
                    help="상위 절반에 해당하는 레이어 수")
    ap.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    ap.add_argument("--scopes", nargs="+", default=["half", "all"],
                    choices=["half", "all"])
    args = ap.parse_args()

    for seed in args.seeds:
        for scope in args.scopes:
            n = args.layers if scope == "half" else -1
            tag = f"{args.label}-{scope}-s{seed}"
            adapter = f"finetuning/output/seeds/{tag}-lora"
            cfg = ROOT / f"finetuning/configs/auto/seeds/{tag}.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(CONFIG.format(
                label=args.label, scope=scope, seed=seed, model=args.model,
                num_layers=n, adapter=f"./{adapter}"))

            print(f"\n════════ 학습: {tag}  ({time.strftime('%H:%M:%S')}) ════════")
            if run([PY, "finetuning/train_mlx_patched.py", "--config", str(cfg)]) != 0:
                print(f"⚠ 학습 실패 — 건너뜀: {tag}")
                continue

            print(f"\n════════ 벤치마크: {tag}  ({time.strftime('%H:%M:%S')}) ════════")
            run([PY, "finetuning/benchmark_korean.py", "--model", args.model,
                 "--adapter", adapter, "--label", tag, "--limit", "1000",
                 "--out", OUT])

    print(f"\n🏁 시드 반복 완료 {time.strftime('%H:%M:%S')}")


if __name__ == "__main__":
    main()
