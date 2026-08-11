"""여러 모델에 걸쳐 '어느 벤치마크가 몇 개 모델에서 무너졌는가'를 집계한다.

단순히 모든 (모델, 벤치마크) 쌍을 세면 안 된다. 두 가지 문제가 있다.

첫째, 베이스가 이미 우연 수준인 벤치마크는 잃을 능력이 없다. 적응 후에도 같은
점수가 나오면 '손상 없음'으로 기록되지만 애초에 잴 것이 없었던 것이다.

둘째, 더 까다로운 문제로 **응답 편향**이 있다. 소형 모델은 특정 선택지에 크게
쏠린 답을 내놓는 경우가 많다. 예컨대 Qwen3 1.7B는 KLUE-NLI 1,000문항 중 782개를
'A'로 답한다. 이때 정확도는 능력이 아니라 편향과 정답 분포의 우연한 정렬을 잰다.
적응이 편향을 옮기기만 해도 정확도가 크게 변하며, 실제로 Qwen3는 적응 후 이
벤치마크에서 14.1%p 상승했다. 이를 능력 향상으로 읽으면 잘못이다.

그래서 정확도 대신 **균형정확도**(클래스별 재현율의 평균)를 신호 판정 기준으로
쓴다. 한 선택지만 찍는 모델은 균형정확도가 정확히 1/k가 되므로 자동으로 걸러진다.
유의성은 정답 레이블을 무작위로 섞어 만든 귀무분포와 비교하는 순열검정으로 본다
(분포 가정이 필요 없다).

  신호 하한: 베이스의 균형정확도가 순열 귀무분포를 유의하게 상회할 것 (α = .05)

이 하한을 통과한 쌍에 대해서만, 손상 여부를 대응표본 McNemar 양측 정확검정으로
판정하고 Bonferroni 보정(α/8)을 적용한다. McNemar는 문항별 정오를 다루므로
균형정확도가 아니라 정확도 기반이지만, 편향이 심한 쌍이 이미 제외되었으므로
해석이 왜곡되지 않는다.

사용법:
  python finetuning/tally_damage.py
  python finetuning/tally_damage.py --scope all     # 전체 레이어 조건만
"""
from __future__ import annotations

import argparse
import collections
import json
from math import comb

import numpy as np
from pathlib import Path

DIR = Path("finetuning/output/benchmark_results_gemma4")

# (표시 이름, 베이스, 상위 절반, 전체 레이어)
# Kanana는 32층이라 기존 'top16'이 정확히 상위 절반이고, Gemma는 'half'가 18/35이다.
MODELS = [
    ("Kanana 2.1B",      "kanana-mlx-base",      "kanana-mlx-top16",  "kanana-mlx-alllayer"),
    ("Gemma-4 E2B",      "gemma4-e2b-base",      "gemma4-e2b-half",   "gemma4-e2b-alllayer"),
    ("EXAONE 4.0 1.2B",  "exaone4-1.2b-base",    "exaone4-1.2b-half", "exaone4-1.2b-all"),
    ("Qwen3 1.7B",       "qwen3-1.7b-base",      "qwen3-1.7b-half",   "qwen3-1.7b-all"),
    ("Llama 3.2 3B",     "llama32-3b-base",      "llama32-3b-half",   "llama32-3b-all"),
    ("HyperCLOVAX 1.5B", "hyperclovax-1.5b-base", "hyperclovax-1.5b-half", "hyperclovax-1.5b-all"),
]

ORDER = ["klue_nli", "kobest_boolq", "kobest_hellaswag", "kobest_copa",
         "haerae", "kmmlu", "kobest_sentineg", "nsmc"]

KIND = {"klue_nli": "추론", "kobest_boolq": "추론", "kobest_hellaswag": "추론",
        "kobest_copa": "추론", "haerae": "지식", "kmmlu": "지식",
        "kobest_sentineg": "분류", "nsmc": "분류"}

ALPHA = 0.05
N_PERM = 999      # 순열검정 반복 수
PERM_SEED = 42


def mcnemar_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(label: str) -> dict | None:
    f = DIR / f"detail_{label}.json"
    if not f.exists():
        return None
    return json.loads(f.read_text())["details"]


def balanced_accuracy(golds, preds) -> float:
    """클래스별 재현율의 평균. 한 선택지만 답하는 모델은 정확히 1/k가 된다."""
    per = collections.defaultdict(lambda: [0, 0])
    for g, p in zip(golds, preds):
        per[g][1] += 1
        per[g][0] += int(g == p)
    return sum(c / n for c, n in per.values()) / len(per)


def has_signal(items: list[dict]) -> tuple[bool, bool, str]:
    """베이스가 측정 가능한 신호를 갖는지 순열검정으로 판정한다.

    반환은 (포함 여부, 약한 신호 여부, 제외 사유)이다. 약한 신호는 제외하지 않되
    결과표에 '~'로 표시해, 손상이 관찰되지 않은 것이 능력 보존 때문인지 애초에
    잴 것이 별로 없었기 때문인지 독자가 구분할 수 있게 한다.
    """
    golds = [x["gold"] for x in items]
    preds = [x["pred"] for x in items]
    k = len(set(golds))
    obs = balanced_accuracy(golds, preds)

    rng = np.random.default_rng(PERM_SEED)
    g = np.array(golds)
    null = np.empty(N_PERM)
    for i in range(N_PERM):
        null[i] = balanced_accuracy(rng.permutation(g), preds)
    p = (1 + int((null >= obs).sum())) / (N_PERM + 1)

    top_share = max(collections.Counter(preds).values()) / len(preds)
    if p > ALPHA:
        return False, False, (f"신호 없음(균형정확도 {obs:.1%}, 우연 {1/k:.1%}, "
                              f"순열 p={p:.3f}, 최빈예측 {top_share:.0%})")
    # 우연 수준을 넘되 여유가 크지 않으면 약한 신호로 표시한다
    weak = obs < 1 / k + 0.10 or top_share > 0.70
    return True, weak, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["half", "all", "both"], default="both")
    args = ap.parse_args()

    scopes = ["half", "all"] if args.scope == "both" else [args.scope]
    bonf = ALPHA / len(ORDER)

    # tally[scope][benchmark] = (손상 모델 수, 유효 모델 수, [상세])
    tally = {s: {b: [0, 0, []] for b in ORDER} for s in scopes}
    excluded: list[str] = []

    for name, lbase, lhalf, lall in MODELS:
        base = load(lbase)
        if base is None:
            continue
        cond = {"half": load(lhalf), "all": load(lall)}

        for bm in ORDER:
            if bm not in base:
                continue
            ok, weak, why = has_signal(base[bm])
            if not ok:
                excluded.append(f"{name:18} {bm:18} {why}")
                continue
            for s in scopes:
                other = cond[s]
                if other is None or bm not in other:
                    continue
                ma = {x["i"]: x for x in base[bm]}
                mb = {x["i"]: x for x in other[bm]}
                common = sorted(set(ma) & set(mb))
                nb = sum(1 for i in common if ma[i]["ok"] and not mb[i]["ok"])
                nc = sum(1 for i in common if mb[i]["ok"] and not ma[i]["ok"])
                p = mcnemar_two_sided(nb, nc)
                delta = (sum(mb[i]["ok"] for i in common)
                         - sum(ma[i]["ok"] for i in common)) / len(common) * 100
                hit = p < bonf and delta < 0
                tally[s][bm][1] += 1
                tally[s][bm][0] += int(hit)
                mark = "*" if hit else ""
                tally[s][bm][2].append(f"{name} {delta:+.1f}pp{mark}{'~' if weak else ''}")

    for s in scopes:
        title = "상위 절반 레이어" if s == "half" else "전체 레이어"
        print(f"\n{'=' * 78}")
        print(f"{title} 적응 — 유효 모델 중 유의하게 무너진 모델 수 "
              f"(Bonferroni α={bonf:.5f})")
        print(f"{'=' * 78}")
        print(f"{'benchmark':<20}{'유형':<6}{'무너짐/유효':>12}   상세")
        print("-" * 78)
        for bm in ORDER:
            hit, valid, detail = tally[s][bm]
            if valid == 0:
                print(f"{bm:<20}{KIND[bm]:<6}{'—':>12}   (유효 모델 없음)")
                continue
            print(f"{bm:<20}{KIND[bm]:<6}{f'{hit}/{valid}':>12}   "
                  f"{', '.join(detail)}")

    if excluded:
        print(f"\n{'=' * 78}")
        print("신호 하한에 걸려 제외한 (모델, 벤치마크) 쌍")
        print(f"{'=' * 78}")
        for line in excluded:
            print("  " + line)


if __name__ == "__main__":
    main()
