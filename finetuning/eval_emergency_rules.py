"""응급 판정 규칙을 개발셋 또는 평가셋으로 채점한다.

개발-평가 분리를 지키기 위해 대상을 명시적으로 지정하게 했다.
  --split dev   연구자가 구성한 29건(응급) + 25건(함정). 규칙 조정에 쓴다.
  --split test  Gemini가 생성한 50건 + 40건. **규칙 확정 후 한 번만** 쓴다.

기준선(baseline)은 운영 중인 intent_classifier의 키워드 규칙,
개선안(improved)은 emergency_detector의 확장 신호 + 문맥 제외다.

사용법:
  python finetuning/eval_emergency_rules.py --split dev
  python finetuning/eval_emergency_rules.py --split dev --show-errors
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DEV = [ROOT / "data/eval/intent_eval_emergency.csv"]
TEST = [ROOT / "data/eval/intent_eval_testset.csv"]


def load(split: str) -> list[dict]:
    paths = DEV if split == "dev" else TEST
    items = []
    for p in paths:
        if not p.exists():
            sys.exit(f"없음: {p}")
        for r in csv.DictReader(p.open(encoding="utf-8-sig")):
            utt = (r.get("발화") or "").strip()
            if not utt:
                continue
            gold = (r.get("정답") or "").strip()
            if not gold:  # 개발셋은 라벨 열 이름이 다르다
                lab = (r.get("확정라벨") or r.get("초벌라벨") or "").strip()
                gold = "EMERGENCY" if lab == "EMERGENCY" else "NOT_EMERGENCY"
            items.append({"utt": utt, "gold": gold,
                          "cat": r.get("범주") or r.get("근거/검토메모", "")})
    return items


def score(items: list[dict], fn, name: str, show_errors: bool) -> dict:
    tp = fp = fn_ = tn = 0
    misses, falses = [], []
    for x in items:
        pred, why = fn(x["utt"])
        want = x["gold"] == "EMERGENCY"
        if pred and want:
            tp += 1
        elif pred and not want:
            fp += 1
            falses.append((x["utt"], why, x["cat"]))
        elif not pred and want:
            fn_ += 1
            misses.append((x["utt"], why, x["cat"]))
        else:
            tn += 1
    rec = tp / (tp + fn_) if tp + fn_ else 0
    prec = tp / (tp + fp) if tp + fp else 0
    f1 = 2 * rec * prec / (rec + prec) if rec + prec else 0
    fpr = fp / (fp + tn) if fp + tn else 0
    print(f"\n── {name} ──")
    print(f"   재현율 {rec:.1%} ({tp}/{tp + fn_})   정밀도 {prec:.1%}   "
          f"F1 {f1:.3f}   오탐률 {fpr:.1%} ({fp}/{fp + tn})")
    if show_errors:
        if misses:
            print(f"   놓친 응급 {len(misses)}건:")
            for u, w, c in misses:
                print(f"     [{c[:10]:10}] {u[:48]}  ← {w}")
        if falses:
            print(f"   오탐 {len(falses)}건:")
            for u, w, c in falses:
                print(f"     [{c[:10]:10}] {u[:48]}  ← {w}")
    return {"recall": rec, "precision": prec, "f1": f1, "fpr": fpr}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--show-errors", action="store_true")
    args = ap.parse_args()

    if args.split == "test":
        print("⚠ 평가셋으로 채점한다. 이 결과를 보고 규칙을 고치면 분리가 무너진다.")

    items = load(args.split)
    n_emg = sum(1 for x in items if x["gold"] == "EMERGENCY")
    print(f"{args.split} 세트: 응급 {n_emg}건, 비응급 {len(items) - n_emg}건")

    from app.graph.intent_classifier import EMERGENCY_KEYWORDS
    from app.graph.emergency_detector import detect

    def baseline(msg: str) -> tuple[bool, str]:
        hits = [k for k in EMERGENCY_KEYWORDS if k in msg.lower()]
        return bool(hits), (hits[0] if hits else "없음")

    a = score(items, baseline, "기준선 (운영 중인 키워드 규칙)", args.show_errors)
    b = score(items, detect, "개선안 (확장 신호 + 문맥 제외)", args.show_errors)

    print(f"\n── 차이 ──")
    for k, label in [("recall", "재현율"), ("precision", "정밀도"),
                     ("f1", "F1"), ("fpr", "오탐률")]:
        d = b[k] - a[k]
        arrow = "↑" if d > 0 else ("↓" if d < 0 else "=")
        unit = "" if k == "f1" else "%p"
        v = d if k == "f1" else d * 100
        print(f"   {label:6} {a[k]:.3f} → {b[k]:.3f}   {arrow} {v:+.1f}{unit}")


if __name__ == "__main__":
    main()
