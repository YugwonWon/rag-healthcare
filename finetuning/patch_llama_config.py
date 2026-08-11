"""transformers 5.13의 과엄격한 LlamaConfig 검증을 무력화한다.

LlamaConfig.validate_architecture는 hidden_size가 num_attention_heads로
나누어떨어질 것을 요구하지만, Kanana-nano-2.1B처럼 head_dim을 명시하는 모델
(1792 hidden / 24 heads / head_dim 128)은 이 조건을 만족하지 않는다. 설정 자체는
유효하며 MLX의 llama 구현도 명시 head_dim을 지원한다.

huggingface_hub의 @strict 데코레이터가 클래스 정의 시점에 검증기를
cls.__class_validators__로 고정하므로, 메서드 교체가 아니라 리스트에서
제거해야 한다.

사용법: Kanana를 MLX로 다루는 스크립트에서 mlx_lm import 전에
    import patch_llama_config  # noqa: F401
"""

from transformers.models.llama.configuration_llama import LlamaConfig

_before = list(getattr(LlamaConfig, "__class_validators__", []))
LlamaConfig.__class_validators__ = [
    v for v in _before if v.__name__ != "validate_architecture"
]
_removed = [v.__name__ for v in _before if v.__name__ == "validate_architecture"]
if _removed:
    print(f"[patch_llama_config] 검증기 제거: {_removed}")
