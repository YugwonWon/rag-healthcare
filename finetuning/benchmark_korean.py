"""
한국어 벤치마크 평가 (MLX 런타임)

논문 표의 "벤치마크 평균(기반) vs (적응 후)" 수치를 산출한다.

설계 의도:
- 베이스 모델과 파인튜닝본을 **같은 런타임·같은 양자화**에서 돌리고 LoRA 어댑터
  유무만 차이나게 한다. GGUF로 재양자화해 비교하면 양자화 손실이 적응 효과와
  섞이므로, MLX 4bit 베이스 + 어댑터 로드 방식을 쓴다.
- 모든 모델을 **동일한 표본(seed 고정)** 으로 평가한다. 표본이 다르면 모델 간
  비교가 성립하지 않는다.
- 채점은 객관식 단일 문자(A/B/C/D) 완전일치. 생성 길이를 짧게 제한해
  모델이 장황하게 답하는 경우에도 첫 선택지를 안정적으로 추출한다.

사용법:
  python finetuning/benchmark_korean.py \
      --model mlx-community/gemma-4-e2b-it-4bit \
      --adapter finetuning/output/gemma4-e2b-counseling-lora \
      --label gemma4-e2b-counseling \
      --limit 300
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

# Kanana처럼 head_dim을 명시하는 Llama 계열 모델은 transformers 5.13의
# 과엄격한 설정 검증에 걸려 로드되지 않는다. mlx_lm import 전에 무력화한다.
sys.path.insert(0, str(Path(__file__).parent))
import patch_llama_config  # noqa: F401,E402

from datasets import load_dataset

# ── 벤치마크 정의 ─────────────────────────────────────────────
# 각 항목: (로더, 문항 생성 함수). 문항 생성 함수는 (질문문자열, 정답문자) 반환.

def _letter(i: int) -> str:
    return "ABCDEFGH"[i]


def load_kobest_boolq():
    ds = load_dataset("skt/kobest_v1", "boolq", split="test")
    def make(r):
        q = (f"다음 글을 읽고 질문에 답하세요.\n\n글: {r['paragraph']}\n"
             f"질문: {r['question']}\n\nA. 아니오\nB. 예")
        return q, _letter(r["label"])
    return ds, make


def load_kobest_copa():
    ds = load_dataset("skt/kobest_v1", "copa", split="test")
    def make(r):
        rel = "원인" if r["question"] == "원인" else "결과"
        q = (f"다음 문장의 {rel}으로 더 적절한 것을 고르세요.\n\n"
             f"문장: {r['premise']}\n\nA. {r['alternative_1']}\nB. {r['alternative_2']}")
        return q, _letter(r["label"])
    return ds, make


def load_kobest_hellaswag():
    ds = load_dataset("skt/kobest_v1", "hellaswag", split="test")
    def make(r):
        opts = "\n".join(f"{_letter(i)}. {r[f'ending_{i+1}']}" for i in range(4))
        q = f"다음 상황에 이어질 내용으로 가장 자연스러운 것을 고르세요.\n\n상황: {r['context']}\n\n{opts}"
        return q, _letter(r["label"])
    return ds, make


def load_kobest_sentineg():
    ds = load_dataset("skt/kobest_v1", "sentineg", split="test")
    def make(r):
        q = f"다음 문장의 감성을 판단하세요.\n\n문장: {r['sentence']}\n\nA. 부정\nB. 긍정"
        return q, _letter(r["label"])
    return ds, make


def load_klue_nli():
    ds = load_dataset("klue/klue", "nli", split="validation")
    def make(r):
        q = (f"두 문장의 관계를 판단하세요.\n\n전제: {r['premise']}\n가설: {r['hypothesis']}\n\n"
             f"A. 함의(entailment)\nB. 중립(neutral)\nC. 모순(contradiction)")
        return q, _letter(r["label"])
    return ds, make


def load_haerae():
    # 6개 서브셋을 합쳐 하나의 한국어 지식·이해 벤치마크로 쓴다.
    # 선택지 컬럼은 소문자 a~e이고 정답도 소문자로 들어온다.
    from datasets import concatenate_datasets
    subsets = ["General Knowledge", "History", "Loan Words",
               "Reading Comprehension", "Rare Words", "Standard Nomenclature"]
    cols = ["question", "a", "b", "c", "d", "e", "answer"]
    # 서브셋에 따라 선택지 e가 전부 비어 float64로 추론되는 경우가 있어
    # 병합 전에 모든 컬럼을 문자열로 맞춘다.
    from datasets import Features, Value
    feats = Features({c: Value("string") for c in cols})
    parts = [load_dataset("HAERAE-HUB/HAE_RAE_BENCH_1.0", s, split="test")
             .select_columns(cols).cast(feats)
             for s in subsets]
    ds = concatenate_datasets(parts)

    def make(r):
        opts = "\n".join(f"{c.upper()}. {r[c]}" for c in "abcde" if r.get(c))
        q = f"{r['question']}\n\n{opts}"
        return q, str(r["answer"]).strip().upper()[:1]
    return ds, make


def load_kmmlu():
    from datasets import concatenate_datasets
    subsets = ["Health", "Biology", "Chemistry", "Korean-History",
               "Psychology", "Social-Welfare", "Education", "Law"]
    parts = []
    for s in subsets:
        try:
            parts.append(load_dataset("HAERAE-HUB/KMMLU", s, split="test")
                         .select_columns(["question", "A", "B", "C", "D", "answer"]))
        except Exception:
            continue
    ds = concatenate_datasets(parts)

    def make(r):
        opts = "\n".join(f"{c}. {r[c]}" for c in "ABCD")
        q = f"다음 질문에 답하세요.\n\n{r['question']}\n\n{opts}"
        ans = r["answer"]
        return q, (_letter(int(ans) - 1) if str(ans).isdigit() else str(ans).strip()[:1])
    return ds, make


def load_nsmc():
    ds = load_dataset("Blpeng/nsmc", split="test")
    def make(r):
        q = f"다음 영화 리뷰의 감성을 판단하세요.\n\n리뷰: {r['document']}\n\nA. 긍정\nB. 부정"
        # label 1=긍정 → A, 0=부정 → B
        return q, ("A" if int(r["label"]) == 1 else "B")
    return ds, make


BENCHMARKS = {
    "kobest_boolq": load_kobest_boolq,
    "kobest_copa": load_kobest_copa,
    "kobest_hellaswag": load_kobest_hellaswag,
    "kobest_sentineg": load_kobest_sentineg,
    "klue_nli": load_klue_nli,
    "haerae": load_haerae,
    "kmmlu": load_kmmlu,
    "nsmc": load_nsmc,
}

INSTRUCTION = "다음 문제의 정답을 A, B, C, D 중 하나의 알파벳으로만 답하세요."


def extract_choice(text: str) -> str:
    """생성 결과에서 첫 선택지 문자를 뽑는다."""
    m = re.search(r"\b([ABCDE])\b", text.strip().upper())
    if m:
        return m.group(1)
    m = re.search(r"([ABCDE])", text.strip().upper())
    return m.group(1) if m else "?"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="MLX 모델 경로/리포 또는 ollama 모델명")
    ap.add_argument("--adapter", default=None, help="LoRA 어댑터 경로(없으면 베이스)")
    ap.add_argument("--backend", choices=["mlx", "ollama"], default="mlx",
                    help="추론 백엔드. ollama는 GGUF로 배포된 모델(Kanana 등) 평가용")
    ap.add_argument("--system", default=None,
                    help="ollama 백엔드에서 Modelfile의 SYSTEM을 덮어쓸 문자열(빈 문자열 가능)")
    ap.add_argument("--label", required=True, help="결과 파일에 기록할 모델 이름")
    ap.add_argument("--limit", type=int, default=300, help="벤치마크당 표본 수")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--benchmarks", default=",".join(BENCHMARKS))
    ap.add_argument("--out", default="finetuning/output/benchmark_results_gemma4")
    args = ap.parse_args()

    if args.backend == "ollama":
        import json as _json
        import urllib.request

        print(f"🤖 ollama 모델: {args.model}")

        def infer(prompt: str) -> str:
            msgs = []
            if args.system is not None:      # Modelfile SYSTEM 덮어쓰기
                msgs.append({"role": "system", "content": args.system})
            msgs.append({"role": "user", "content": prompt})
            payload = {
                "model": args.model, "messages": msgs, "stream": False,
                "think": False,              # Gemma4 계열의 사고 토큰 차단(무시하는 모델은 영향 없음)
                "keep_alive": "10m",
                "options": {"temperature": 0.0, "num_predict": 12, "num_ctx": 4096},
            }
            req = urllib.request.Request(
                "http://127.0.0.1:11434/api/chat",
                data=_json.dumps(payload).encode(), method="POST",
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return _json.loads(r.read().decode())["message"]["content"]
    else:
        from mlx_lm import load, generate
        from mlx_lm.sample_utils import make_sampler

        print(f"🤖 모델 로드: {args.model}" + (f" + {args.adapter}" if args.adapter else " (베이스)"))
        model, tokenizer = load(args.model, adapter_path=args.adapter)
        sampler = make_sampler(temp=0.0)  # 그리디 — 재현 가능하게

        def infer(prompt: str) -> str:
            msgs = [{"role": "user", "content": prompt}]
            # Gemma-4는 기본적으로 thinking 토큰을 먼저 출력해 짧은 생성에서는
            # 사고 과정만 나오고 정답이 안 나온다(서빙 경로의 think:false와 동일 취지).
            try:
                text = tokenizer.apply_chat_template(
                    msgs, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
            return generate(model, tokenizer, prompt=text, max_tokens=12,
                            sampler=sampler, verbose=False)

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    results = []
    details = {}          # 벤치마크명 → 문항별 정오답(McNemar 검정용)

    for name in args.benchmarks.split(","):
        name = name.strip()
        if name not in BENCHMARKS:
            continue
        print(f"\n📊 {name}")
        ds, make = BENCHMARKS[name]()

        idx = list(range(len(ds)))
        random.Random(args.seed).shuffle(idx)
        idx = sorted(idx[: args.limit])          # 동일 seed → 모든 모델이 같은 문항
        correct = errors = 0
        t0 = time.time()

        # 문항별 정오답을 기록한다. 베이스와 적응본이 완전히 같은 문항을 풀므로
        # 대응표본이 되고, McNemar 검정으로 차이의 유의성을 볼 수 있다.
        # 집계값만 저장하면 이 검정을 사후에 할 수 없어 문항 단위로 남긴다.
        per_item = []

        for n, i in enumerate(idx, 1):
            try:
                q, gold = make(ds[i])
                prompt = f"{INSTRUCTION}\n\n{q}\n\n정답:"
                out = infer(prompt)
                pred = extract_choice(out)
                ok = pred == gold
                if ok:
                    correct += 1
                per_item.append({"i": i, "gold": gold, "pred": pred, "ok": ok})
            except Exception:
                errors += 1
                per_item.append({"i": i, "gold": None, "pred": None, "ok": False,
                                 "error": True})
            if n % 50 == 0:
                print(f"   {n}/{len(idx)} … 정확도 {correct/n:.1%}", flush=True)

        total = len(idx)
        acc = correct / total if total else 0.0
        elapsed = time.time() - t0
        print(f"   ✅ {name}: {acc:.1%} ({correct}/{total}) | {elapsed:.0f}초 | 오류 {errors}")
        results.append({"model": args.label, "benchmark": name, "accuracy": acc,
                        "correct": correct, "total": total, "errors": errors,
                        "seconds": round(elapsed, 1)})
        details[name] = per_item

    avg = sum(r["accuracy"] for r in results) / len(results) if results else 0
    print(f"\n🏁 {args.label} 평균: {avg:.1%}")
    path = outdir / f"summary_{args.label}.json"
    path.write_text(json.dumps(
        {"model": args.label, "base": args.model, "adapter": args.adapter,
         "backend": args.backend, "system_override": args.system,
         "limit": args.limit, "seed": args.seed,
         "average": avg, "results": results},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"💾 저장: {path}")

    dpath = outdir / f"detail_{args.label}.json"
    dpath.write_text(json.dumps(
        {"model": args.label, "limit": args.limit, "seed": args.seed,
         "details": details},
        ensure_ascii=False), encoding="utf-8")
    print(f"💾 문항별 결과: {dpath}")


if __name__ == "__main__":
    main()
