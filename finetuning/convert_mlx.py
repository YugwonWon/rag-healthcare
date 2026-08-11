"""임의의 HF 모델을 MLX 4bit(그룹 64, affine)로 변환한다.

기존 Kanana·Gemma-4 조건과 양자화 설정이 같아야 요인설계에서 양자화가 교란
변수로 들어오지 않는다. 그래서 비트 수와 그룹 크기를 인자로 받지 않고 고정한다.

두 가지 우회를 포함한다.
  1) transformers의 과엄격한 LlamaConfig 검증 (patch_llama_config 참조)
  2) 저장소 이름을 그대로 넘기면 README·이미지까지 요구해 IncompleteSnapshotError가
     나므로, 변환에 필요한 파일만 받아 그 로컬 경로를 넘긴다.

사용법:
  python finetuning/convert_mlx.py --repo Qwen/Qwen3-1.7B --out finetuning/models_mlx/qwen3-1.7b-4bit
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patch_llama_config  # noqa: F401,E402  — mlx_lm import 전에 와야 한다

from huggingface_hub import snapshot_download  # noqa: E402
from mlx_lm.convert import convert  # noqa: E402

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.py"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    if out.exists():
        print(f"이미 있음, 생략: {out}")
        return

    local = snapshot_download(args.repo, allow_patterns=PATTERNS)
    print(f"스냅샷: {local}")
    print(f"변환: {args.repo} → {out} (4bit, group_size 64)")
    convert(hf_path=local, mlx_path=str(out),
            quantize=True, q_bits=4, q_group_size=64)
    print("완료")


if __name__ == "__main__":
    main()
