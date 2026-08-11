"""모델 하나에 대해 요인설계 한 바퀴를 돌린다.

  변환(MLX 4bit) → 베이스 벤치 → 상위 절반 학습·벤치 → 전체 레이어 학습·벤치

요인 B는 '상위 절반', 곧 ⌈L/2⌉개 레이어로 정의한다. 절대 개수(예: 16개)로 두면
레이어 수가 다른 모델 사이에서 처치의 강도가 달라져 비교가 성립하지 않는다.
L은 변환된 모델의 config.json에서 직접 읽으므로 모델마다 손으로 맞출 필요가 없다.

학습 자료는 {"messages": [...]} 형식이라 mlx_lm이 각 모델의 대화 서식을 적용한다.
따라서 모델이 바뀌어도 자료를 다시 만들지 않는다.

양자화는 4비트·그룹 64·affine으로 고정한다. 기존 Kanana·Gemma-4 조건과 같은
설정이어야 양자화가 교란 변수로 들어오지 않는다.

사용법:
  python finetuning/run_factorial.py --repo LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct --label exaone35-2.4b
  python finetuning/run_factorial.py --repo mlx-community/gemma-4-e2b-it-4bit --label gemma4-e2b --only half
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = str(ROOT / "finetuning/.venv-mlx/bin/python")
OUT = "finetuning/output/benchmark_results_gemma4"
DATA = "./finetuning/data_gemma4/mlx"

CONFIG = """# 자동 생성 — {label} × {scope}
# run_factorial.py가 만든 파일이다. 손으로 고치지 말 것.
model: {model}
train: true
data: {data}

fine_tune_type: lora
num_layers: {num_layers}          # {note}
lora_parameters:
  rank: 8
  dropout: 0.15
  scale: 16.0

batch_size: 2
grad_accumulation_steps: 4
iters: 90
learning_rate: 1.0e-5
max_seq_length: 1024

steps_per_report: 5
steps_per_eval: 15
val_batches: -1
save_every: 15

adapter_path: {adapter}
seed: 42
"""


def log(msg: str) -> None:
    print(f"\n════════ {msg}  ({time.strftime('%H:%M:%S')}) ════════", flush=True)


def run(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def convert(repo: str, mlx_path: Path) -> None:
    """이미 MLX 4bit이면 그대로 쓰고, 아니면 변환한다."""
    if mlx_path.exists():
        print(f"변환 생략(이미 있음): {mlx_path}")
        return
    if "mlx-community" in repo and "4bit" in repo:
        print(f"변환 생략(이미 MLX 4bit 저장소): {repo}")
        return
    log(f"MLX 4bit 변환: {repo}")
    code = run([PY, "finetuning/convert_mlx.py", "--repo", repo,
                "--out", str(mlx_path)])
    if code != 0:
        sys.exit(f"변환 실패: {repo}")


def layer_count(model_ref: str) -> int:
    """config.json에서 레이어 수를 읽는다. Gemma처럼 text_config에 중첩된 경우도 처리."""
    p = Path(model_ref)
    if p.exists():
        cfg = json.loads((p / "config.json").read_text())
    else:
        from huggingface_hub import hf_hub_download
        cfg = json.loads(Path(hf_hub_download(model_ref, "config.json")).read_text())
    for key in ("num_hidden_layers", "n_layers", "num_layers"):
        if isinstance(cfg.get(key), int):
            return cfg[key]
    for sub in ("text_config", "llm_config"):
        c = cfg.get(sub) or {}
        for key in ("num_hidden_layers", "n_layers", "num_layers"):
            if isinstance(c.get(key), int):
                return c[key]
    sys.exit(f"레이어 수를 찾지 못했다: {model_ref}")


def bench(model_ref: str, label: str, adapter: str | None) -> None:
    log(f"벤치마크: {label}")
    cmd = [PY, "finetuning/benchmark_korean.py", "--model", model_ref,
           "--label", label, "--limit", "1000", "--out", OUT]
    if adapter:
        cmd += ["--adapter", adapter]
    if run(cmd) != 0:
        print(f"⚠ 벤치마크 실패: {label}")


def train(cfg_path: Path, label: str) -> bool:
    log(f"학습: {label}")
    return run([PY, "finetuning/train_mlx_patched.py",
                "--config", str(cfg_path)]) == 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="HF 저장소 또는 로컬 MLX 경로")
    ap.add_argument("--label", required=True, help="결과 파일에 쓸 짧은 이름")
    ap.add_argument("--only", choices=["base", "half", "all"], action="append",
                    help="특정 조건만 수행 (반복 지정 가능). 생략하면 전부")
    args = ap.parse_args()

    only = set(args.only) if args.only else {"base", "half", "all"}
    mlx_path = ROOT / "finetuning/models_mlx" / f"{args.label}-4bit"
    convert(args.repo, mlx_path)
    model_ref = args.repo if not mlx_path.exists() else f"./finetuning/models_mlx/{args.label}-4bit"

    L = layer_count(model_ref if mlx_path.exists() else args.repo)
    half = math.ceil(L / 2)
    print(f"\n레이어 {L}개 → 상위 절반 = {half}개 ({half / L * 100:.1f}%)")

    if "base" in only:
        bench(model_ref, f"{args.label}-base", None)

    for scope, n in (("half", half), ("all", -1)):
        if scope not in only:
            continue
        adapter = f"finetuning/output/{args.label}-{scope}-lora"
        cfg = ROOT / f"finetuning/configs/auto/{args.label}_{scope}.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(CONFIG.format(
            label=args.label, scope=scope, model=model_ref, data=DATA,
            num_layers=n, adapter=f"./{adapter}",
            note=(f"상위 절반 = {half}/{L}" if scope == "half"
                  else f"전체 {L}개. -1 → model.layers[0:]"),
        ))
        if train(cfg, f"{args.label} {scope} ({n})"):
            bench(model_ref, f"{args.label}-{scope}", adapter)
        else:
            print(f"⚠ 학습 실패 — 벤치마크 건너뜀: {args.label} {scope}")

    log(f"🏁 {args.label} 완료")


if __name__ == "__main__":
    main()
