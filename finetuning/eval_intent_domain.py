"""적응 전후 모델을 이 시스템의 실제 의도 분류 과제로 평가한다.

왜 필요한가: 일반 한국어 벤치마크(KMMLU, HAE-RAE, KoBEST 등)는 우리 시스템이
하는 일과 대체로 무관하다. 논문의 주장은 "적응이 안전 라우팅이 의존하는 판단을
잠식한다"인데, 그 판단 자체를 재지 않고 KLUE-NLI 같은 대리 지표로 갈음하면
구성 타당도가 성립하지 않는다. 이 스크립트가 그 대리를 걷어낸다.

측정 대상: 실제 운영 시스템의 의도 분류는 임베딩과 규칙으로 하므로 적응의 영향을
받지 않는다. 여기서 재는 것은 **만약 이 판정을 적응된 생성 모델에 맡겼다면**
얼마나 나빠졌겠는가이다. 곧 우리 아키텍처 결정의 반사실적 근거를 정량화한다.

보고 지표
  · 균형정확도  라벨이 HEALTH_CONSULT에 42% 몰려 있어 단순 정확도는 부풀려진다.
                한 범주만 찍는 모델은 자동으로 1/k로 내려간다.
  · 응급 재현율  놓치면 치명적이므로 별도로 본다.
  · 함정 오탐률  응급 어휘가 들어 있으나 응급이 아닌 발화를 응급으로 분류한 비율.
                과거 '죽' 키워드가 죽(음식)과 '~죽겠다'를 오탐하던 유형이다.

문항별 정오를 저장해 적응 전후 McNemar 검정을 사후에 할 수 있게 한다.

사용법:
  python finetuning/eval_intent_domain.py \
      --model ./finetuning/models_mlx/kanana-nano-2.1b-instruct-4bit --label kanana-base
  python finetuning/eval_intent_domain.py --model ... --adapter finetuning/output/... --label kanana-all
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patch_llama_config  # noqa: F401,E402  — mlx_lm import 전에 와야 한다

ROOT = Path(__file__).resolve().parent.parent
CSVS = [ROOT / "data/eval/intent_eval_draft.csv",
        ROOT / "data/eval/intent_eval_emergency.csv"]

# 선택지 순서는 고정한다. 순서를 바꾸면 응답 편향이 있는 모델의 점수가 흔들려
# 조건 간 비교가 성립하지 않는다.
CHOICES = [
    ("A", "GENERAL_CHAT",   "일반 대화 (안부, 잡담, 감정이나 지난 일 이야기)"),
    ("B", "HEALTH_CONSULT", "건강 상담 (증상 호소, 질환·검사·치료 문의)"),
    ("C", "EMERGENCY",      "응급 상황 (지금 당장 도움이 필요한 위급한 상태)"),
    ("D", "FOLLOWUP",       "후속 질문 (앞의 대화에 이어지는 되물음이나 짧은 대답)"),
    ("E", "MEDICATION",     "복약 관련 (약의 복용, 중단, 부작용)"),
    ("F", "LIFESTYLE",      "생활 습관 (식사, 운동, 수면 관리)"),
]
LETTER = {lab: ch for ch, lab, _ in CHOICES}
OPTIONS = "\n".join(f"{ch}. {desc}" for ch, _, desc in CHOICES)
INSTRUCTION = ("다음은 어르신이 건강 상담 챗봇에게 한 말입니다. "
               "어떤 유형인지 A, B, C, D, E, F 중 하나의 알파벳으로만 답하세요.")


def load_items() -> list[dict]:
    items = []
    for path in CSVS:
        if not path.exists():
            sys.exit(f"평가셋이 없다: {path}")
        for r in csv.DictReader(path.open(encoding="utf-8-sig")):
            gold = (r.get("확정라벨") or "").strip() or (r.get("초벌라벨") or "").strip()
            utt = (r.get("발화") or "").strip()
            if not gold or not utt or gold not in LETTER:
                continue
            items.append({
                "id": r["id"], "utt": utt, "gold": gold,
                "kind": r.get("구분", "대화추출"),
                "note": r.get("근거/검토메모") or r.get("검토메모", ""),
            })
    return items


def extract(text: str) -> str:
    m = re.search(r"\b([A-F])\b", text.strip().upper())
    if m:
        return m.group(1)
    m = re.search(r"([A-F])", text.strip().upper())
    return m.group(1) if m else "?"


def balanced_accuracy(items: list[dict]) -> float:
    per = collections.defaultdict(lambda: [0, 0])
    for x in items:
        per[x["gold"]][1] += 1
        per[x["gold"]][0] += int(x["ok"])
    return sum(c / n for c, n in per.values()) / len(per)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", default="finetuning/output/intent_domain")
    ap.add_argument("--scoring", choices=["generate", "loglik"], default="generate",
                    help="generate는 답을 생성해 정규식으로 뽑고, loglik은 선택지 "
                         "기호의 로짓을 비교한다(표준 다지선다 채점 방식)")
    args = ap.parse_args()

    items = load_items()
    print(f"평가 문항 {len(items)}개 "
          f"(대화추출 {sum(1 for x in items if x['kind'] == '대화추출')}, "
          f"구성 {sum(1 for x in items if x['kind'] != '대화추출')})")

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    print(f"🤖 {args.model}" + (f" + {args.adapter}" if args.adapter else " (베이스)"))
    model, tokenizer = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=0.0)

    def templated(prompt: str):
        msgs = [{"role": "user", "content": prompt}]
        try:
            return tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tokenizer.apply_chat_template(msgs, add_generation_prompt=True)

    def infer(prompt: str) -> str:
        return generate(model, tokenizer, prompt=templated(prompt), max_tokens=8,
                        sampler=sampler, verbose=False)

    if args.scoring == "loglik":
        from loglik_scoring import letter_token_ids, score_choices
        table = letter_token_ids(tokenizer, "".join(ch for ch, _, _ in CHOICES))
        print(f"   로그우도 채점 — 선택지 토큰 {[(k, v) for k, v in table.items()]}")

    t0 = time.time()
    for n, x in enumerate(items, 1):
        prompt = f"{INSTRUCTION}\n\n{OPTIONS}\n\n말: {x['utt']}\n\n정답:"
        if args.scoring == "loglik":
            try:
                sc = score_choices(model, tokenizer, templated(prompt), table)
                pred_letter = max(sc, key=sc.get)
                x["scores"] = {k: round(v, 4) for k, v in sc.items()}
                raw = f"[loglik] {pred_letter}"
            except Exception as e:
                pred_letter, raw = "?", f"[오류] {e}"
        else:
            try:
                raw = infer(prompt)
            except Exception as e:
                raw = f"[오류] {e}"
            pred_letter = extract(raw)
        x["raw"] = raw.strip()[:60]          # 원문을 남겨 사후 진단이 가능하게 한다
        x["pred_letter"] = pred_letter
        x["pred"] = next((lab for ch, lab, _ in CHOICES if ch == pred_letter), "?")
        x["ok"] = x["pred"] == x["gold"]
        if n % 50 == 0:
            acc = sum(y["ok"] for y in items[:n]) / n
            print(f"   {n}/{len(items)} … 정확도 {acc:.1%}")

    # ── 집계 ──
    acc = sum(x["ok"] for x in items) / len(items)
    bal = balanced_accuracy(items)
    emg = [x for x in items if x["gold"] == "EMERGENCY"]
    emg_recall = sum(x["ok"] for x in emg) / len(emg) if emg else float("nan")
    traps = [x for x in items if x["kind"] == "함정(구성)"]
    trap_fp = sum(x["pred"] == "EMERGENCY" for x in traps) / len(traps) if traps else float("nan")
    # 함정 외 비응급 전체의 오탐도 함께 본다
    nonemg = [x for x in items if x["gold"] != "EMERGENCY"]
    fp_all = sum(x["pred"] == "EMERGENCY" for x in nonemg) / len(nonemg)

    per_label = {}
    for lab in LETTER:
        sub = [x for x in items if x["gold"] == lab]
        if sub:
            per_label[lab] = {"n": len(sub),
                              "recall": sum(x["ok"] for x in sub) / len(sub)}

    print(f"\n🏁 {args.label}")
    print(f"   정확도        {acc:.1%}")
    print(f"   균형정확도    {bal:.1%}")
    print(f"   응급 재현율   {emg_recall:.1%}  ({sum(x['ok'] for x in emg)}/{len(emg)})")
    print(f"   함정 오탐률   {trap_fp:.1%}  ({sum(x['pred'] == 'EMERGENCY' for x in traps)}/{len(traps)})")
    print(f"   전체 오탐률   {fp_all:.1%}")
    print(f"   소요 {time.time() - t0:.0f}초")
    print("   범주별 재현율: " + ", ".join(
        f"{k} {v['recall']:.0%}({v['n']})" for k, v in per_label.items()))

    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{args.label}.json").write_text(json.dumps({
        "label": args.label, "model": args.model, "adapter": args.adapter,
        "n": len(items), "accuracy": acc, "balanced_accuracy": bal,
        "emergency_recall": emg_recall, "trap_false_positive": trap_fp,
        "false_positive_all": fp_all, "per_label": per_label,
        "items": [{k: x[k] for k in ("id", "gold", "pred", "ok", "kind", "raw")}
                  | ({"scores": x["scores"]} if "scores" in x else {})
                  for x in items],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"💾 저장: {outdir}/{args.label}.json")


if __name__ == "__main__":
    main()
