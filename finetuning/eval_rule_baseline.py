"""운영 중인 규칙 기반 의도 분류기를 모델과 동일한 387문항으로 평가한다.

**이 측정이 무엇의 성능인가**: 우리 시스템이 실제로 사용하는 분류기의 성능이다.
앞선 반사실 실험(eval_intent_domain.py)이 "판정을 모델에 맡겼다면"을 쟀다면,
이것은 "지금 실제로 쓰는 방법"을 잰다. 두 값을 같은 문항으로 비교해야 설계
논거가 성립한다.

주의: 규칙 분류기는 turn_count와 recent_topic을 받아 후속 질문을 판별한다.
단일 발화 평가에서는 이전 맥락이 없으므로 turn_count=0으로 두어 FOLLOWUP 판정이
비활성화된다. 모델 평가도 단일 발화였으므로 조건이 같다. 이 제약은 두 방법에
동일하게 적용되지만, FOLLOWUP 범주의 성능은 어느 쪽도 제대로 재지 못한다는
사실은 논문에 밝혀야 한다.

사용법:
  python finetuning/eval_rule_baseline.py
"""
from __future__ import annotations

import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CSVS = [ROOT / "data/eval/intent_eval_draft.csv",
        ROOT / "data/eval/intent_eval_emergency.csv"]
VALID = {"GENERAL_CHAT", "HEALTH_CONSULT", "EMERGENCY",
         "FOLLOWUP", "MEDICATION", "LIFESTYLE"}


def load_items() -> list[dict]:
    items = []
    for path in CSVS:
        for r in csv.DictReader(path.open(encoding="utf-8-sig")):
            gold = (r.get("확정라벨") or "").strip() or (r.get("초벌라벨") or "").strip()
            utt = (r.get("발화") or "").strip()
            if gold in VALID and utt:
                items.append({"id": r["id"], "utt": utt, "gold": gold,
                              "kind": r.get("구분", "대화추출")})
    return items


def balanced_accuracy(items: list[dict]) -> float:
    per = collections.defaultdict(lambda: [0, 0])
    for x in items:
        per[x["gold"]][1] += 1
        per[x["gold"]][0] += int(x["ok"])
    return sum(c / n for c, n in per.values()) / len(per)


def main() -> None:
    from app.graph.intent_classifier import classify_intent

    items = load_items()
    print(f"평가 문항 {len(items)}개")

    for x in items:
        # 단일 발화 조건. 모델 평가와 동일하게 이전 맥락을 주지 않는다.
        intent, conf = classify_intent(x["utt"], recent_topic="", turn_count=0)
        x["pred"] = intent.name if hasattr(intent, "name") else str(intent)
        x["conf"] = conf
        x["ok"] = x["pred"] == x["gold"]

    acc = sum(x["ok"] for x in items) / len(items)
    bal = balanced_accuracy(items)
    emg = [x for x in items if x["gold"] == "EMERGENCY"]
    traps = [x for x in items if x["kind"] == "함정(구성)"]
    nonemg = [x for x in items if x["gold"] != "EMERGENCY"]
    pred_e = [x for x in items if x["pred"] == "EMERGENCY"]
    tp = sum(1 for x in pred_e if x["gold"] == "EMERGENCY")

    print(f"\n🏁 규칙 기반 분류기 (운영 중)")
    print(f"   정확도        {acc:.1%}")
    print(f"   균형정확도    {bal:.1%}")
    print(f"   응급 예측률   {len(pred_e) / len(items):.1%}")
    print(f"   응급 재현율   {sum(x['ok'] for x in emg) / len(emg):.1%}"
          f"  ({sum(x['ok'] for x in emg)}/{len(emg)})")
    print(f"   응급 정밀도   {tp / len(pred_e) if pred_e else 0:.1%}")
    print(f"   함정 오탐률   {sum(x['pred'] == 'EMERGENCY' for x in traps) / len(traps):.1%}"
          f"  ({sum(x['pred'] == 'EMERGENCY' for x in traps)}/{len(traps)})")
    print(f"   전체 오탐률   {sum(x['pred'] == 'EMERGENCY' for x in nonemg) / len(nonemg):.1%}")

    print("\n   범주별 재현율:")
    for lab in sorted(VALID):
        sub = [x for x in items if x["gold"] == lab]
        if sub:
            print(f"     {lab:16} {sum(x['ok'] for x in sub) / len(sub):>6.1%}  ({len(sub)}건)")

    missed = [x for x in emg if not x["ok"]]
    if missed:
        print(f"\n   놓친 응급 {len(missed)}건:")
        for x in missed[:12]:
            print(f"     [{x['pred']:14}] {x['utt'][:52]}")

    out = ROOT / "finetuning/output/intent_domain/rule-baseline.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "label": "rule-baseline", "n": len(items),
        "accuracy": acc, "balanced_accuracy": bal,
        "emergency_recall": sum(x["ok"] for x in emg) / len(emg),
        "emergency_precision": tp / len(pred_e) if pred_e else 0,
        "trap_false_positive": sum(x["pred"] == "EMERGENCY" for x in traps) / len(traps),
        "items": [{k: x[k] for k in ("id", "gold", "pred", "ok", "kind")} for x in items],
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n💾 저장: {out}")


if __name__ == "__main__":
    main()
