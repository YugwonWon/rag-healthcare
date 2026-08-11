"""같은 문항을 로그우도 방식으로 채점한다 — 채점 프로토콜 비교용.

왜: benchmark_korean.py는 모델에게 답을 **생성**시키고 출력에서 첫 A~E 글자를
정규식으로 뽑는다. 이 방식은 모델의 응답 형식과 선택지 편향을 그대로 점수에
반영한다. 실제로 Qwen3는 KLUE-NLI 1,000문항 중 782개를 'A'로 답했고,
HyperCLOVAX는 98%를 한 선택지로 답했다. 이런 모델의 점수 변화는 능력이 아니라
편향의 이동을 잰다.

이 벤치마크들(KMMLU, KoBEST, HAE-RAE)의 표준 채점은 로그우도 비교다. 각 선택지를
프롬프트 뒤에 붙였을 때의 조건부 확률을 계산해 가장 높은 것을 답으로 삼는다.
형식을 지키지 못해도, 특정 글자를 선호해도 점수에 영향이 없다.

설계: 프롬프트와 문항은 생성 방식과 **완전히 동일**하게 두고 채점만 바꾼다.
그래야 두 결과의 차이가 채점 방식에서만 나온다.

구현: 선택지 글자가 모두 단일 토큰이면 프롬프트를 한 번만 통과시켜 마지막 위치의
분포에서 각 글자의 로그확률을 읽는다(문항당 순전파 1회). 여러 토큰이면 선택지별로
따로 채점한다.

사용법:
  python finetuning/benchmark_loglik.py --model ./finetuning/models_mlx/... --label kanana-base-ll
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patch_llama_config  # noqa: F401,E402

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

from benchmark_korean import BENCHMARKS, INSTRUCTION  # noqa: E402

LETTERS = "ABCDE"


def option_letters(gold_pool: set[str]) -> list[str]:
    """이 벤치마크가 실제로 쓰는 선택지 글자만 후보로 둔다."""
    return [c for c in LETTERS if c in gold_pool]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--limit", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    ap.add_argument("--out", default="finetuning/output/benchmark_loglik")
    args = ap.parse_args()

    from mlx_lm import load

    print(f"🤖 {args.model}" + (f" + {args.adapter}" if args.adapter else " (베이스)"))
    model, tokenizer = load(args.model, adapter_path=args.adapter)

    def chat_ids(prompt_text: str) -> list[int]:
        """생성 방식(benchmark_korean.py)과 **동일한** 대화 서식을 적용한다.

        이 단계를 빠뜨리면 모델이 학습된 입력 형태가 아닌 원문을 받게 되어
        확률 분포가 무너진다. 실제로 Gemma-4는 서식 없이 채점했을 때 이진
        과제인 NSMC에서 48.3%로 우연 수준(50%) 아래가 나왔다.
        """
        msgs = [{"role": "user", "content": prompt_text}]
        try:
            return tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, add_generation_prompt=True)

    def letter_variants(letters: list[str]) -> dict[str, int] | None:
        """선행 공백 유무 중 어느 표기를 쓸지 정하고 단일 토큰 id를 준다.

        토크나이저에 따라 'A'와 ' A'가 서로 다른 토큰이다(Gemma-4는 236776과
        562). '정답:' 뒤에 이어지는 자연스러운 표기가 무엇인지는 모델마다
        다르므로, 모든 선택지가 단일 토큰이 되는 표기를 고른다. 두 표기 모두
        가능하면 뒤에서 확률이 높은 쪽을 쓴다.
        """
        cand = {}
        for prefix in ("", " "):
            ids = {}
            for c in letters:
                t = tokenizer.encode(prefix + c, add_special_tokens=False)
                if len(t) != 1:
                    ids = None
                    break
                ids[c] = t[0]
            if ids:
                cand[prefix] = ids
        return cand or None

    variants = letter_variants  # 이름만 노출

    def make_scorer(letters: list[str]):
        cand = letter_variants(letters)
        if cand is None:
            sys.exit(f"선택지 {letters}를 단일 토큰으로 표현할 수 없다")

        def score(prompt_text: str) -> dict[str, float]:
            base = chat_ids(prompt_text)
            logits = model(mx.array([base]))
            lp = nn.log_softmax(logits[0, -1].astype(mx.float32))
            # 표기 후보 가운데 전체 확률질량이 큰 쪽을 쓴다. 한 문항 안에서는
            # 모든 선택지에 같은 표기를 적용하므로 비교가 공정하다.
            best, best_mass = None, -1e30
            for prefix, ids in cand.items():
                mass = max(float(lp[i]) for i in ids.values())
                if mass > best_mass:
                    best, best_mass = ids, mass
            return {c: float(lp[i]) for c, i in best.items()}

        return score

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    results, details = [], {}

    for name in args.benchmarks.split(","):
        name = name.strip()
        if name not in BENCHMARKS:
            continue
        print(f"\n📊 {name}")
        ds, make = BENCHMARKS[name]()
        idx = list(range(len(ds)))
        random.Random(args.seed).shuffle(idx)
        idx = sorted(idx[: args.limit])   # 생성 방식과 동일한 문항 집합

        # 이 벤치마크의 정답 글자 집합을 먼저 파악한다
        pool = set()
        for i in idx[:200]:
            try:
                pool.add(make(ds[i])[1])
            except Exception:
                pass
        letters = option_letters(pool) or list("ABCD")
        score = make_scorer(letters)

        correct = errors = 0
        per_item = []
        t0 = time.time()
        for n, i in enumerate(idx, 1):
            try:
                q, gold = make(ds[i])
                prompt = f"{INSTRUCTION}\n\n{q}\n\n정답:"
                s = score(prompt)
                pred = max(s, key=s.get)
                ok = pred == gold
                correct += ok
                per_item.append({"i": i, "gold": gold, "pred": pred, "ok": ok})
            except Exception as e:
                errors += 1
                per_item.append({"i": i, "gold": None, "pred": None, "ok": False,
                                 "err": str(e)[:80]})
            if n % 200 == 0:
                print(f"   {n}/{len(idx)} … 정확도 {correct / n:.1%}")
        acc = correct / max(1, len(idx))
        print(f"   ✅ {name}: {acc:.1%} ({correct}/{len(idx)}) | "
              f"{time.time() - t0:.0f}초 | 오류 {errors} | 선택지 {letters}")
        results.append({"benchmark": name, "accuracy": acc, "correct": correct,
                        "total": len(idx), "errors": errors})
        details[name] = per_item

    avg = sum(r["accuracy"] for r in results) / max(1, len(results))
    tot_c = sum(r["correct"] for r in results)
    tot_n = sum(r["total"] for r in results)
    print(f"\n🏁 {args.label} 평균: {avg:.1%} | 문항가중 {tot_c / tot_n:.1%}")
    (outdir / f"summary_{args.label}.json").write_text(json.dumps(
        {"model": args.label, "scoring": "loglikelihood", "base": args.model,
         "adapter": args.adapter, "limit": args.limit, "seed": args.seed,
         "average": avg, "micro": tot_c / tot_n, "results": results},
        ensure_ascii=False, indent=1), encoding="utf-8")
    (outdir / f"detail_{args.label}.json").write_text(json.dumps(
        {"model": args.label, "details": details}, ensure_ascii=False),
        encoding="utf-8")
    print(f"💾 저장: {outdir}")


if __name__ == "__main__":
    main()
