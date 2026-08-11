"""Kanana-nano-2.1B를 MLX 4bit로 변환한다 (transformers 검증 우회 포함).

왜 우회가 필요한가:
  transformers 5.13의 LlamaConfig.validate_architecture는 hidden_size가
  num_attention_heads로 나누어떨어질 것을 요구한다. 그런데 Kanana는 head_dim을
  128로 명시하는 구조라(1792 hidden, 24 heads, head_dim 128) 이 조건을 만족하지
  않고, 그 결과 토크나이저 로드 단계에서 예외가 난다.

  이 설정 자체는 유효하다 — MLX의 llama 구현도 `args.head_dim or hidden_size //
  n_heads`로 명시 head_dim을 지원한다(mlx_lm/models/llama.py). 즉 모델이 잘못된
  게 아니라 검증기가 과하게 엄격한 것이므로, 해당 검증만 무력화하고 변환한다.
  라이브러리 파일은 수정하지 않고 이 스크립트 실행 중에만 패치한다.

사용법:
  python finetuning/convert_kanana_mlx.py
"""
import sys

from transformers.models.llama.configuration_llama import LlamaConfig

# huggingface_hub의 @strict 데코레이터는 클래스 정의 시점에 검증기들을
# cls.__class_validators__ 리스트로 고정해 둔다. 따라서 메서드를 교체해도
# 이미 등록된 함수가 그대로 호출되므로, 리스트에서 직접 빼야 한다.
_removed = [v for v in getattr(LlamaConfig, "__class_validators__", [])
            if v.__name__ == "validate_architecture"]
LlamaConfig.__class_validators__ = [
    v for v in getattr(LlamaConfig, "__class_validators__", [])
    if v.__name__ != "validate_architecture"
]
print(f"검증기 제거: {[v.__name__ for v in _removed] or '없음(이미 통과하는 버전)'}")

from huggingface_hub import snapshot_download
from mlx_lm.convert import convert

REPO = "kakaocorp/kanana-nano-2.1b-instruct"
MLX_PATH = "./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit"

# 리포 이름을 그대로 넘기면 README·이미지까지 포함한 전체 스냅샷을 요구해
# IncompleteSnapshotError가 난다(변환에는 불필요한 파일들). 필요한 파일만 받아
# 그 로컬 경로를 넘긴다.
local_path = snapshot_download(
    REPO, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]
)
print(f"스냅샷: {local_path}")

print(f"변환: {REPO} → {MLX_PATH} (4bit, group_size 64)")
convert(
    hf_path=local_path,
    mlx_path=MLX_PATH,
    quantize=True,
    q_bits=4,
    q_group_size=64,
)
print("완료")
