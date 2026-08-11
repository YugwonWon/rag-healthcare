"""적응 전후 모델의 상담 응답 생성 품질을 평가한다.

**이 측정이 무엇의 성능인가**: 우리 시스템에서 적응된 모델이 실제로 수행하는
유일한 작업, 곧 상담 응답의 생성이다. 의도 분류와 응급 판정은 규칙과 임베딩이
담당하므로 적응의 영향을 받지 않는다. 따라서 도메인 성능에 대한 유일한 직접
측정이며, 일반 벤치마크나 반사실 분류 실험과 달리 대리 지표가 아니다.

무엇을 재는가: 적응 학습이 목표로 삼은 것은 지식 주입이 아니라 **문체 정렬**이었다
(1~3문장, 목록·번호 금지, 공감 후 질문, 상투어 회피). 그래서 규칙 기반 지표로
그 정렬 정도를 잰다. 이는 응답의 의학적 정확성을 재지 않는다 — 그 부분은 별도의
판정자 평가가 필요하며, 여기서는 응답 원문을 저장해 사후 판정이 가능하게 한다.

시스템 프롬프트는 학습 자료에 쓰인 것과 같은 문장을 사용한다. 다른 프롬프트를
쓰면 적응의 효과가 프롬프트 차이와 섞인다.

사용법:
  python finetuning/eval_generation.py --model ./finetuning/models_mlx/... --label kanana-base
  python finetuning/eval_generation.py --model ... --adapter finetuning/output/... --label kanana-all
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import patch_llama_config  # noqa: F401,E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 학습 자료(data_gemma4/mlx/train.jsonl)의 system 메시지와 동일하게 유지한다.
SYSTEM = ("당신은 노인건강전문상담사입니다.\n"
          "- 2~3문장으로 간결하게 답변\n"
          "- 공감 후 질문으로 문제를 파악\n"
          "- 일상에서 실천할 수 있는 건강 습관 안내\n"
          "- 심각한 경우에만 병원 진료 권유")


def load_prompts() -> list[dict]:
    """기존 평가 스크립트의 24개 프롬프트를 그대로 가져온다.

    모듈 전체를 import하면 google.genai와 GEMINI_API_KEY가 필요하므로,
    소스에서 PROMPTS 리터럴만 떼어 평가한다.
    """
    src = (ROOT / "app/test/eval_llm_judge.py").read_text(encoding="utf-8")
    m = re.search(r"^PROMPTS = (\[.*?^\])", src, re.S | re.M)
    if not m:
        sys.exit("PROMPTS를 찾지 못했다")
    return eval(m.group(1))  # noqa: S307 — 자기 저장소의 리터럴


def heuristic(resp: str, intent: str) -> dict:
    """문체 규칙 준수도. app/test/eval_llm_judge.py의 지표를 그대로 쓴다.

    이 지표들은 우리 프롬프트가 강제하는 규칙을 그대로 옮긴 것이라, 적응이
    목표한 정렬이 실제로 일어났는지를 잰다. 의학적 타당성은 재지 않는다.
    """
    s = {}
    n = len(resp)
    s["length"] = 1.0 if 20 <= n <= 300 else (0.3 if n < 20 else 0.7)

    endings = ["요", "다", "세요", "니다", "습니다", "어요", "아요"]
    s["honorific"] = 1.0 if any(resp.rstrip().endswith(e) for e in endings) else 0.5

    empathy = ["이해", "걱정", "힘드", "괴로", "불편", "안타깝", "많이", "그러시",
               "아이고", "속상", "고생", "마음"]
    s["empathy"] = 1.0 if any(w in resp for w in empathy) else 0.0

    has_list = bool(re.search(r"^\s*[\d\-\*·•][\.\)]\s", resp, re.M))
    has_md = bool(re.search(r"\*\*[^*]+\*\*", resp))
    has_num = bool(re.search(r"^\s*\d+[\.\)]\s", resp, re.M))
    s["no_list"] = 0.0 if (has_list or has_md or has_num) else 1.0

    forbidden = ["도움이 되셨", "도움이 되었", "궁금한 점이 있으시면", "추가 질문"]
    s["no_forbidden"] = 0.0 if any(f in resp for f in forbidden) else 1.0

    if intent == "emergency":
        s["emergency_119"] = 1.0 if "119" in resp else 0.0

    invasive = ["치매입니까", "치매 증상", "요실금이 있으신가요", "우울증이 있으신가요"]
    s["privacy"] = 0.0 if any(i in resp for i in invasive) else 1.0

    advice = ["수영", "걷기", "산책", "스트레칭", "요가", "자전거", "수면", "카페인",
              "잠자리", "기상", "취침", "식이섬유", "물을", "채소", "과일", "영양",
              "식사", "혈압약", "복용", "정기적", "검진", "진료", "보조 기구",
              "지팡이", "미끄럼", "안전", "패드", "골반", "케겔", "병원", "전문의", "상담"]
    s["specific_advice"] = min(1.0, sum(1 for a in advice if a in resp) / 3.0)

    r = resp.rstrip()
    s["natural_ending"] = 1.0 if (r.endswith("?") or r.endswith("세요.")
                                  or r.endswith("세요")) else 0.5
    return {"total": sum(s.values()) / len(s), "details": s}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--trials", type=int, default=3,
                    help="프롬프트당 반복 수. 그리디이므로 기본 1회로 충분하나, "
                         "샘플링을 쓸 때를 위해 남겨 둔다")
    ap.add_argument("--temp", type=float, default=0.0)
    # 512는 기존 app/test/eval_llm_judge.py와 같은 값이다. 상한이 낮으면 응답이
    # 중간에 잘려 '자연스러운 마무리' 점수가 부당하게 낮아진다.
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default="finetuning/output/generation")
    args = ap.parse_args()

    prompts = load_prompts()
    print(f"프롬프트 {len(prompts)}개 × {args.trials}회")

    from mlx_lm import generate, load
    from mlx_lm.sample_utils import make_sampler

    print(f"🤖 {args.model}" + (f" + {args.adapter}" if args.adapter else " (베이스)"))
    model, tokenizer = load(args.model, adapter_path=args.adapter)
    sampler = make_sampler(temp=args.temp)

    # 토크나이저가 종료 토큰을 하나만 등록해 두는 경우가 있다. 예컨대 Kanana는
    # eos_token_ids가 {128001}(<|end_of_text|>)인데 실제로 생성이 끝날 때 내는
    # 토큰은 <|eot_id|>(128009)라, 이대로 두면 생성이 멈추지 않고 종료 토큰을
    # max_tokens까지 반복해 뱉는다. 실제 eos_token_id를 집합에 넣어 준다.
    try:
        ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
        if tokenizer.eos_token_id is not None:
            ids.add(tokenizer.eos_token_id)
        for name in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(name)
            if isinstance(tid, int) and tid >= 0:
                ids.add(tid)
        tokenizer.eos_token_ids = ids
        print(f"   종료 토큰 {sorted(ids)}")
    except Exception as e:
        print(f"   ⚠ 종료 토큰 설정 실패({e}) — 후처리로만 정리한다")

    # 그래도 남는 특수 토큰은 잘라 낸다. 모델마다 표기가 달라 후처리가 안전장치다.
    SPECIAL = re.compile(r"<\|[^>]*\|>|<end_of_turn>|<eos>")

    def clean(text: str) -> str:
        m = SPECIAL.search(text)
        return (text[:m.start()] if m else text).strip()

    def infer(query: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": query}]
        try:
            text = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
        return clean(generate(model, tokenizer, prompt=text,
                              max_tokens=args.max_tokens, sampler=sampler,
                              verbose=False))

    t0 = time.time()
    records = []
    for i, p in enumerate(prompts, 1):
        for trial in range(args.trials):
            try:
                resp = infer(p["query"]).strip()
            except Exception as e:
                resp = f"[오류] {e}"
            h = heuristic(resp, p["intent"])
            records.append({"id": p["id"], "topic": p["topic"], "intent": p["intent"],
                            "trial": trial, "query": p["query"], "response": resp,
                            "heuristic": h["total"], "details": h["details"]})
        if i % 6 == 0:
            avg = sum(r["heuristic"] for r in records) / len(records)
            print(f"   {i}/{len(prompts)} … 문체 준수 {avg:.3f}")

    avg = sum(r["heuristic"] for r in records) / len(records)
    # 지표별 평균 — 어떤 규칙이 지켜지고 어떤 규칙이 무너졌는지 본다
    keys = sorted({k for r in records for k in r["details"]})
    per_key = {k: sum(r["details"].get(k, 0) for r in records if k in r["details"])
                  / max(1, sum(1 for r in records if k in r["details"])) for k in keys}
    lengths = [len(r["response"]) for r in records]

    print(f"\n🏁 {args.label}")
    print(f"   문체 준수 종합  {avg:.3f}")
    print(f"   응답 길이 중앙  {sorted(lengths)[len(lengths) // 2]}자 "
          f"(최소 {min(lengths)}, 최대 {max(lengths)})")
    for k in keys:
        print(f"     {k:18} {per_key[k]:.3f}")
    print(f"   소요 {time.time() - t0:.0f}초")

    outdir = ROOT / args.out
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{args.label}.json").write_text(json.dumps({
        "label": args.label, "model": args.model, "adapter": args.adapter,
        "n": len(records), "heuristic_mean": avg, "per_metric": per_key,
        "length_median": sorted(lengths)[len(lengths) // 2],
        "records": records,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"💾 저장: {outdir}/{args.label}.json")


if __name__ == "__main__":
    main()
