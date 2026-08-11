"""다지선다를 로그우도 비교로 채점한다 — 생성+정규식 추출의 대안.

왜 필요한가: 생성 방식은 모델이 선택지 기호를 실제로 뱉어야 채점된다. 그래서
출력 형식의 문제가 능력의 문제로 오인된다. 실제로 본 연구에서 한 모델은 문항의
98%를 한 선택지로 답했고, 다른 모델에서는 선택지 기호가 아예 나오지 않는 응답이
187건 있었다. 사고 과정 토큰을 먼저 내놓는 모델에서는 생성 길이 제한이 답을 밀어내
정확도가 0%로 측정되기도 한다.

로그우도 방식은 생성하지 않는다. 프롬프트를 한 번 통과시켜 다음 토큰의 로짓에서
선택지 기호들만 비교한다. 파싱 실패가 원리적으로 불가능하고, 사고 토큰과도 무관하며,
생성 루프가 없어 더 빠르다. lm-evaluation-harness를 비롯한 표준 평가 도구가 다지선다
과제에 쓰는 방식이기도 하다.

토큰화 주의: 모델마다 "A"와 " A"(앞 공백)의 토큰이 다르고 어느 쪽이 자연스러운
연속인지도 다르다. 그래서 각 기호의 변형들을 모두 인코딩해 가장 큰 로짓을 취한다.
"""
from __future__ import annotations

import mlx.core as mx


def letter_token_ids(tokenizer, letters: str) -> dict[str, list[int]]:
    """각 선택지 기호에 대응하는 단일 토큰 id 목록을 만든다.

    "A", " A", "\n A" 등 변형을 시도해 단일 토큰으로 인코딩되는 것만 모은다.
    변형이 여럿이면 채점 시 그중 최대 로짓을 쓴다.
    """
    table: dict[str, list[int]] = {}
    for ch in letters:
        ids = []
        for variant in (ch, " " + ch, "\n" + ch, "▁" + ch):
            try:
                t = tokenizer.encode(variant, add_special_tokens=False)
            except TypeError:                      # 일부 토크나이저는 인자를 안 받는다
                t = tokenizer.encode(variant)
            if len(t) == 1 and t[0] not in ids:
                ids.append(t[0])
        if not ids:                                # 단일 토큰이 없으면 첫 토큰으로 대체
            try:
                t = tokenizer.encode(ch, add_special_tokens=False)
            except TypeError:
                t = tokenizer.encode(ch)
            if t:
                ids.append(t[0])
        table[ch] = ids
    return table


def score_choices(model, tokenizer, prompt_text,
                  table: dict[str, list[int]]) -> dict[str, float]:
    """프롬프트 한 번 통과 후 선택지 기호별 로짓을 모두 돌려준다.

    argmax만 취하면 조건마다 작동점이 하나씩만 관측되어 판별 능력과 판정 문턱을
    구별할 수 없다. 연속 점수를 남겨 두어야 ROC와 보정 곡선을 사후에 그릴 수 있다.

    prompt_text는 apply_chat_template의 반환값으로, 문자열이거나 토큰 id 목록이다.
    """
    if isinstance(prompt_text, str):
        ids = tokenizer.encode(prompt_text)
    else:
        ids = list(prompt_text)
    logits = model(mx.array([ids]))
    last = logits[0, -1]
    mx.eval(last)
    return {ch: (max(float(last[t]) for t in tids) if tids else float("-inf"))
            for ch, tids in table.items()}


def score_choice(model, tokenizer, prompt_text, table: dict[str, list[int]]) -> str:
    """선택지 기호들의 로짓을 비교해 하나를 고른다."""
    scores = score_choices(model, tokenizer, prompt_text, table)
    return max(scores, key=scores.get) if scores else "?"


__all__ = ["letter_token_ids", "score_choice", "score_choices"]
