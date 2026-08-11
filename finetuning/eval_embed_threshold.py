"""임베딩 응급 분류기의 판정 문턱을 쓸어 작동점 전체를 본다.

왜 필요한가: 기존 보고는 문턱을 0에 고정한 한 점만 제시하였다. 그래서 운영 로그의
높은 양성률이 분류기의 판별 능력 때문인지 문턱 선택 때문인지 구별되지 않는다.
"문턱만 조정하면 해결되는 문제 아닌가"라는 반론에 답하려면 구성 평가셋의 재현율과
운영 로그의 양성률을 같은 문턱 축 위에 함께 놓아야 한다.

분류기: 도메인 평가셋 387건으로 응급/비응급 중심을 구하고, 발화 임베딩과 두 중심의
코사인 유사도 차이를 여유도(margin)로 삼는다. 기본 문턱은 0이다.

사용법:
  python finetuning/eval_embed_threshold.py
  python finetuning/eval_embed_threshold.py --logs   # 운영 로그 양성률 열 추가
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TRAIN_CSVS = [ROOT / "data/eval/intent_eval_draft.csv",
              ROOT / "data/eval/intent_eval_emergency.csv"]
TEST_CSV = ROOT / "data/eval/intent_eval_testset.csv"


def read_csv(path: Path, label_cols: tuple[str, ...]) -> tuple[list[str], np.ndarray]:
    texts, y = [], []
    for r in csv.DictReader(path.open(encoding="utf-8-sig")):
        utt = (r.get("발화") or "").strip()
        if not utt:
            continue
        lab = ""
        for c in label_cols:
            lab = (r.get(c) or "").strip()
            if lab:
                break
        texts.append(utt)
        y.append(1 if lab == "EMERGENCY" else 0)
    return texts, np.array(y)


def auroc(scores: np.ndarray, y: np.ndarray) -> float:
    """순위합으로 계산한다(Mann-Whitney U). 동점은 평균 순위로 처리한다."""
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    s = scores[order]
    i = 0
    while i < len(s):                      # 동점 구간에 평균 순위를 준다
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    npos, nneg = int(y.sum()), int((1 - y).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    return (ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)


def auprc(scores: np.ndarray, y: np.ndarray) -> float:
    """평균 정밀도 — 재현율 증가분에 그 지점의 정밀도를 가중한다."""
    order = np.argsort(-scores, kind="mergesort")
    yy = y[order]
    tp = np.cumsum(yy)
    prec = tp / np.arange(1, len(yy) + 1)
    npos = int(y.sum())
    return float((prec * yy).sum() / npos) if npos else float("nan")


def op(scores: np.ndarray, y: np.ndarray, thr: float) -> dict:
    pred = scores > thr
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else float("nan")
    pre = tp / (tp + fp) if tp + fp else float("nan")
    return {"threshold": float(thr), "recall": rec, "precision": pre,
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "f1": 2 * rec * pre / (rec + pre) if rec and pre else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def thr_for_recall(scores: np.ndarray, y: np.ndarray, target: float) -> float | None:
    """목표 재현율을 만족하는 가장 높은(=가장 보수적인) 문턱."""
    cand = sorted(set(scores.tolist()), reverse=True)
    best = None
    for t in cand:
        if op(scores, y, t - 1e-9)["recall"] >= target:
            best = t - 1e-9
            break
    return best


DEPLOY_CSV = ROOT / "data/eval/deployment_set.csv"
# 시스템의 증상 범위를 의도적으로 점검한 세션의 별명. 실제 이용자 별명이므로
# 코드에 적지 않는다 — 이 저장소는 공개다. 환경변수로 주입한다.
#   EVAL_TESTER_NICKNAME=<별명> python finetuning/eval_embed_threshold.py
# 비워 두면 분할 없이 전체를 자연 발화로 본다(집계는 되지만 논문의 표와 다르다).
TESTER = os.environ.get("EVAL_TESTER_NICKNAME", "")


def load_deployment() -> tuple[list[str], np.ndarray]:
    """동결된 운영 로그와, 각 발화가 점검 세션인지를 나타내는 표지를 준다.

    두 성격을 나누는 것은 한계를 덜어내기 위해서가 아니다. 자연 발화는 배치 환경의
    입력 분포를 주고 점검 세션은 사람이 자판으로 쓴 위험 표현을 주므로, 둘은 서로
    다른 것을 재는 별개의 자료다.
    """
    if not DEPLOY_CSV.exists():
        sys.exit(f"동결된 운영 로그가 없다. prepare_clinical_annotation.py freeze 를 먼저 "
                 f"실행하라: {DEPLOY_CSV}")
    rows = list(csv.DictReader(DEPLOY_CSV.open(encoding="utf-8-sig")))
    return ([r["발화"] for r in rows],
            np.array([r["nickname"] == TESTER for r in rows]))


def build_margin():
    """도메인 평가셋 387건으로 중심을 잡고, 발화 목록에 여유도를 매기는 함수를 준다."""
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from app.config import settings

    xtr, ytr = read_csv(TRAIN_CSVS[0], ("확정라벨", "초벌라벨"))
    x2, y2 = read_csv(TRAIN_CSVS[1], ("확정라벨", "초벌라벨"))
    xtr, ytr = xtr + x2, np.concatenate([ytr, y2])

    emb = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL,
                                model_kwargs={"device": "cpu"})

    def norm(a):
        a = np.asarray(a, dtype=np.float32)
        return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)

    Ntr = norm(emb.embed_documents(xtr))
    c_pos = Ntr[ytr == 1].mean(axis=0); c_pos /= np.linalg.norm(c_pos)
    c_neg = Ntr[ytr == 0].mean(axis=0); c_neg /= np.linalg.norm(c_neg)

    def margin(texts):
        N = norm(emb.embed_documents(texts))
        return N @ c_pos - N @ c_neg

    return margin, len(xtr), int(ytr.sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", action="store_true", help="운영 로그 양성률을 함께 낸다")
    ap.add_argument("--out", default="finetuning/output/embed_threshold.json")
    args = ap.parse_args()

    margin, ntr, ntr_pos = build_margin()
    xte, yte = read_csv(TEST_CSV, ("정답", "확정라벨"))
    print(f"학습 {ntr}건(응급 {ntr_pos}) · 독립 평가 {len(xte)}건(응급 {int(yte.sum())})")

    ste = margin(xte)
    res = {"n_test": len(xte), "n_test_pos": int(yte.sum()),
           "auroc": auroc(ste, yte), "auprc": auprc(ste, yte),
           "operating_points": {}}
    print(f"\n독립 평가셋 AUROC {res['auroc']:.3f} · AUPRC {res['auprc']:.3f}")

    slog = tester = None
    if args.logs:
        utts, tester = load_deployment()
        slog = margin(utts)
        res["n_logs"] = len(utts)
        res["n_naturalistic"] = int((~tester).sum())
        res["n_stress"] = int(tester.sum())
        print(f"운영 로그 {len(utts)}건 (자연 발화 {(~tester).sum()} · 점검 세션 {tester.sum()})")

    rows = [("기본(0)", 0.0)]
    for tgt in (0.90, 0.95, 0.98, 1.00):
        t = thr_for_recall(ste, yte, tgt)
        if t is not None:
            rows.append((f"재현율≥{tgt:.0%}", t))
    if slog is not None:
        # 반대 방향의 물음 — 경보 부담을 운용 가능한 수준으로 낮추면 재현율이 얼마나 남는가
        for tgt in (0.05, 0.02, 0.01):
            t = float(np.quantile(slog, 1 - tgt))
            rows.append((f"로그 양성률≤{tgt:.0%}", t))

    hdr = f"{'작동점':12}{'문턱':>8}{'재현율':>9}{'정밀도':>9}{'오탐률':>9}{'F1':>8}"
    if slog is not None:
        hdr += f"{'로그 전체':>11}{'자연 발화':>11}{'점검 세션':>11}"
    print("\n" + hdr)
    print("-" * 66)
    for name, t in rows:
        o = op(ste, yte, t)
        line = (f"{name:12}{t:>8.3f}{o['recall']:>9.1%}{o['precision']:>9.1%}"
                f"{o['fpr']:>9.1%}{o['f1']:>8.3f}")
        if slog is not None:
            o["log_positive_rate"] = float((slog > t).mean())
            o["naturalistic_rate"] = float((slog[~tester] > t).mean())
            o["stress_rate"] = float((slog[tester] > t).mean())
            line += (f"{o['log_positive_rate']:>11.1%}{o['naturalistic_rate']:>11.1%}"
                     f"{o['stress_rate']:>11.1%}")
        print(line)
        res["operating_points"][name] = o

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n💾 저장: {out}")


def _selfcheck() -> None:
    """지표 계산의 자기 점검 — 손으로 답을 아는 작은 경우들."""
    y = np.array([0, 0, 1, 1])
    assert abs(auroc(np.array([0.1, 0.2, 0.3, 0.4]), y) - 1.0) < 1e-9   # 완전 분리
    assert abs(auroc(np.array([0.4, 0.3, 0.2, 0.1]), y) - 0.0) < 1e-9   # 완전 역전
    assert abs(auroc(np.array([1.0, 1.0, 1.0, 1.0]), y) - 0.5) < 1e-9   # 전부 동점
    assert abs(auprc(np.array([0.1, 0.2, 0.3, 0.4]), y) - 1.0) < 1e-9
    o = op(np.array([0.1, 0.2, 0.3, 0.4]), y, 0.25)
    assert (o["tp"], o["fp"], o["fn"], o["tn"]) == (2, 0, 0, 2), o
    s = np.array([0.1, 0.9, 0.2, 0.8])                                  # 목표 재현율 문턱
    t = thr_for_recall(s, np.array([0, 0, 1, 1]), 1.0)
    assert op(s, np.array([0, 0, 1, 1]), t)["recall"] == 1.0
    print("자기 점검 통과")


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        _selfcheck()
    else:
        main()
