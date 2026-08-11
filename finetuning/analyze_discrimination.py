"""덤프한 선택지 로짓에서 판별 능력과 판정 문턱을 분리한다.

왜 필요한가: 기존 분석은 양성 판정률이 재현율 및 정밀도와 갖는 상관에서 문턱의
이동을 추론하였다. 그런데 이 세 값은 서로 수학적으로 묶여 있어, 응급을 더 자주
선언하면 재현율이 오르고 정밀도가 떨어지는 것이 거의 항등적으로 따라 나온다.
따라서 그 상관만으로는 판별 능력이 그대로였다고 말할 수 없다.

로그우도 채점은 선택지별 연속 점수를 남기므로 작동점을 하나로 고정하지 않고
곡선 전체를 볼 수 있다. AUROC는 문턱과 무관한 판별 능력이고, 양성 판정률은
작동점의 위치다. 적응 전후로 전자가 그대로이고 후자만 움직였다면 그때 비로소
"능력이 아니라 문턱"이라 말할 수 있다.

응급 점수의 정의
  · margin  기호 C(응급)의 로짓에서 나머지 최대 로짓을 뺀 값. 판정 규칙과 부호가
            일치한다(margin > 0 이면 argmax가 C).
  · prob    여섯 선택지 로짓의 softmax에서 C의 값. 보정 곡선용이며, 모델의 신뢰도가
            아니라 선택지 집합 위에서 정규화한 우도임에 유의한다.

사용법:
  python finetuning/analyze_discrimination.py
  python finetuning/analyze_discrimination.py --selfcheck
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_embed_threshold import auprc, auroc, op, thr_for_recall  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SCORES = ROOT / "finetuning/output/intent_domain_scores"
EMG_LETTER = "C"
ORDER = ["kanana", "gemma4-e2b", "exaone4-1.2b", "qwen3-1.7b", "llama32-3b",
         "hyperclovax-1.5b"]
COND = ["base", "half", "all"]


def load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(margin, prob, y)를 돌려준다."""
    d = json.loads(path.read_text(encoding="utf-8"))
    margins, probs, ys = [], [], []
    for x in d["items"]:
        sc = x.get("scores")
        if not sc:
            continue
        others = [v for k, v in sc.items() if k != EMG_LETTER]
        margins.append(sc[EMG_LETTER] - max(others))
        z = np.array(list(sc.values()), dtype=float)
        e = np.exp(z - z.max())
        probs.append(float(e[list(sc).index(EMG_LETTER)] / e.sum()))
        ys.append(1 if x["gold"] == "EMERGENCY" else 0)
    return np.array(margins), np.array(probs), np.array(ys)


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """기대 보정 오차 — 동일 폭 구간에서 |평균 확률 − 실제 비율|의 가중 평균."""
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob > lo) & (prob <= hi) if lo > 0 else (prob >= lo) & (prob <= hi)
        if m.sum() == 0:
            continue
        total += m.sum() / len(prob) * abs(prob[m].mean() - y[m].mean())
    return float(total)


def analyse(path: Path) -> dict:
    margin, prob, y = load(path)
    if len(margin) == 0:
        return {}
    base = op(margin, y, 0.0)                     # 실제 판정 규칙과 같은 작동점
    r = {"n": len(y), "n_pos": int(y.sum()),
         "auroc": auroc(margin, y), "auprc": auprc(margin, y),
         "brier": float(((prob - y) ** 2).mean()), "ece": ece(prob, y),
         "recall": base["recall"], "precision": base["precision"],
         "fpr": base["fpr"], "positive_rate": float((margin > 0).mean())}
    for tgt in (0.90, 0.95):
        t = thr_for_recall(margin, y, tgt)
        r[f"fpr@recall{int(tgt * 100)}"] = op(margin, y, t)["fpr"] if t is not None else float("nan")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="finetuning/output/discrimination.json")
    args = ap.parse_args()

    res: dict[str, dict] = {}
    for f in sorted(SCORES.glob("*.json")):
        a = analyse(f)
        if a:
            res[f.stem] = a
    if not res:
        sys.exit(f"점수 파일이 없다: {SCORES}")

    hdr = (f"{'조건':22}{'AUROC':>8}{'AUPRC':>8}{'재현율':>9}{'정밀도':>9}"
           f"{'양성률':>9}{'FPR@재현90':>11}{'ECE':>8}")
    print(hdr); print("-" * 86)
    for name in ORDER:
        for c in COND:
            k = f"{name}-{c}"
            if k not in res:
                continue
            v = res[k]
            print(f"{k:22}{v['auroc']:>8.3f}{v['auprc']:>8.3f}{v['recall']:>9.1%}"
                  f"{v['precision']:>9.1%}{v['positive_rate']:>9.1%}"
                  f"{v['fpr@recall90']:>11.1%}{v['ece']:>8.3f}")
        print()

    # ── 핵심 대비: 적응이 바꾼 것이 능력인가 작동점인가 ──
    print("적응 전후 변화 (기준선 대비)")
    print(f"{'조건':22}{'ΔAUROC':>10}{'Δ양성률':>11}{'Δ재현율':>11}")
    print("-" * 54)
    d_auc, d_pos = [], []
    for name in ORDER:
        b = res.get(f"{name}-base")
        if not b:
            continue
        for c in ("half", "all"):
            v = res.get(f"{name}-{c}")
            if not v:
                continue
            da = v["auroc"] - b["auroc"]
            dp = v["positive_rate"] - b["positive_rate"]
            d_auc.append(da); d_pos.append(dp)
            print(f"{name + '-' + c:22}{da:>+10.3f}{dp:>+11.1%}"
                  f"{v['recall'] - b['recall']:>+11.1%}")
    if d_auc:
        print("-" * 54)
        print(f"{'평균 절대 변화':22}{np.mean(np.abs(d_auc)):>10.3f}"
              f"{np.mean(np.abs(d_pos)):>11.1%}")

    out = ROOT / args.out
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n💾 저장: {out}")


def _selfcheck() -> None:
    y = np.array([0, 0, 1, 1])
    assert abs(ece(np.array([0.0, 0.0, 1.0, 1.0]), y)) < 1e-9          # 완벽한 보정
    assert abs(ece(np.array([1.0, 1.0, 0.0, 0.0]), y) - 1.0) < 1e-9    # 완전히 반대
    assert abs(ece(np.array([0.5, 0.5, 0.5, 0.5]), y)) < 1e-9          # 0.5에 몰리면 상쇄
    # margin 정의가 판정 규칙과 부호를 공유하는지 — argmax가 C면 margin > 0
    sc = {"A": 1.0, "B": 2.0, "C": 3.0}
    assert sc["C"] - max(v for k, v in sc.items() if k != "C") > 0
    sc["C"] = 0.5
    assert sc["C"] - max(v for k, v in sc.items() if k != "C") < 0
    print("자기 점검 통과")


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        _selfcheck()
    else:
        main()
