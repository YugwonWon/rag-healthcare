"""응급/의도 판정 한 건의 실제 비용을 잰다 — 원고 §3.1이 인용하는 162~460ms의 출처.

왜 필요한가: 원고는 처음에 생성 방식의 값(300~500ms)을 인용했으나, §3.4가 채점에
실제로 쓴 방식은 선택지 로그우도다. 로그우도는 생성 루프 없이 프롬프트를 한 번만
통과시키므로 비용이 다르다. 인용한 값과 측정한 방법이 어긋나면 심사에서 걸린다.

두 방식을 같은 모델·같은 문항·같은 장비에서 나란히 재어 원고에 쓸 값을 확정한다.

사용법:
  finetuning/.venv-mlx/bin/python finetuning/time_decision_latency.py            # 기본 모델
  finetuning/.venv-mlx/bin/python finetuning/time_decision_latency.py <모델경로>

2026-08-10 실측 (Apple M4, 4비트, 40문항 p50):
  EXAONE 4.0 1.2B   로그우도 162ms / 생성 205ms
  HyperCLOVAX 1.5B  로그우도 197ms / 생성 303ms
  Qwen3 1.7B        로그우도 249ms / 생성 373ms
  Kanana 2.1B       로그우도 264ms / 생성 442ms
  Gemma-4 E2B       로그우도 298ms / 생성 248ms   ← 유일하게 역전
  Llama 3.2 3B      로그우도 460ms / 생성 563ms

Gemma-4만 로그우도가 생성보다 느린 것은 측정 오차가 아니라 구현 차이로 보인다.
score_choices는 전체 시퀀스를 한 번에 통과시키는 데 반해 mlx_lm.generate는 프롬프트를
잘라 KV 캐시로 처리하므로, 이 모델에서는 후자가 더 유리하게 도는 것으로 읽힌다.
범위(162~460ms)는 이 역전과 무관하다.
"""
from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

FT = Path(__file__).resolve().parent
sys.path.insert(0, str(FT))

from eval_intent_domain import CHOICES, INSTRUCTION, OPTIONS, load_items  # noqa: E402
from loglik_scoring import letter_token_ids, score_choices  # noqa: E402
from mlx_lm import generate, load  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

MODEL = sys.argv[1] if len(sys.argv) > 1 else str(
    FT / "models_mlx/kanana-nano-2.1b-instruct-4bit")
N = 40          # 문항 수 — p50/p90이 안정되는 최소 규모
N_GEN = 15      # 생성은 느려 표본을 줄인다
WARMUP = 3      # 첫 호출은 그래프 컴파일이 섞여 버린다


def pct(xs: list[float], p: float) -> float:
    return sorted(xs)[min(int(len(xs) * p), len(xs) - 1)]


def main() -> None:
    items = load_items()[:N]
    print(f"모델: {Path(MODEL).name} · 문항 {len(items)}건")

    model, tokenizer = load(MODEL)
    sampler = make_sampler(temp=0.0)
    table = letter_token_ids(tokenizer, "".join(ch for ch, _, _ in CHOICES))

    def templated(p: str):
        msgs = [{"role": "user", "content": p}]
        try:
            return tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, add_generation_prompt=True)

    prompts = [templated(f"{INSTRUCTION}\n\n{OPTIONS}\n\n말: {x['utt']}\n\n정답:")
               for x in items]
    ntok = [len(p) if not isinstance(p, str) else len(tokenizer.encode(p))
            for p in prompts]
    print(f"프롬프트 길이: 중앙값 {statistics.median(ntok):.0f}토큰 "
          f"(최소 {min(ntok)}, 최대 {max(ntok)})\n")

    for _ in range(WARMUP):
        score_choices(model, tokenizer, prompts[0], table)

    loglik = []
    for p in prompts:
        t = time.perf_counter()
        score_choices(model, tokenizer, p, table)
        loglik.append((time.perf_counter() - t) * 1000)

    gen = []
    for p in prompts[:N_GEN]:
        t = time.perf_counter()
        generate(model, tokenizer, prompt=p, max_tokens=8,
                 sampler=sampler, verbose=False)
        gen.append((time.perf_counter() - t) * 1000)

    for name, xs in (("로그우도(prefill 1회)", loglik), ("생성(max_tokens=8)", gen)):
        print(f"{name:24s} n={len(xs):3d}  "
              f"p50={pct(xs, .5):7.1f}ms  p90={pct(xs, .9):7.1f}ms  "
              f"평균={statistics.mean(xs):7.1f}ms")


if __name__ == "__main__":
    main()
