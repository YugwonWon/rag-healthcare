"""mlx_lm lora를 LlamaConfig 검증 패치와 함께 실행한다.

`python -m mlx_lm lora`로 직접 돌리면 patch_llama_config가 적용되지 않아
Kanana(hidden 1792 / heads 24 / head_dim 128 명시)가 검증에서 거부된다.
벤치마크 스크립트와 동일한 패치를 먼저 적용한 뒤 같은 CLI를 호출한다.

사용법 (인자는 `mlx_lm lora`와 완전히 동일):
  python finetuning/train_mlx_patched.py --config finetuning/configs/kanana_top16_config.yaml
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import patch_llama_config  # noqa: F401,E402  — mlx_lm import 전에 와야 한다

from mlx_lm.lora import main  # noqa: E402

if __name__ == "__main__":
    main()
