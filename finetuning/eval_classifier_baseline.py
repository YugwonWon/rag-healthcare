"""전용 분류기로 응급을 판정한다 — 규칙·생성 모델에 이은 세 번째 선택지.

왜 필요한가: 본 연구는 온디바이스 지연 예산 안의 선택지를 어휘 규칙과 생성 모델
프롬프팅 둘로 놓았으나, 대화 시스템에서 의도 분류의 표준 방법은 그 둘이 아니라
**전용 분류기 학습**이다. 문장 임베딩 위에 얕은 분류기를 얹으면 CPU에서 수십 ms에
동작하므로, 가속기를 점유하는 생성 모델과 달리 응답 생성과 자원을 다투지 않는다.
제품 관점에서 이것이 가장 현실적인 배치이며, 이를 빠뜨린 비교는 불완전하다.

설계: 규칙 개선 실험과 동일한 분리 원칙을 따른다. 학습에는 도메인 평가셋 387건을
쓰고, 평가에는 연구자가 열람하지 않은 별도 생성 평가셋 90건을 쓴다. 임베딩 모델은
운영 시스템이 쓰는 것과 같은 KURE-v1이다.

두 가지 분류기를 비교한다.
  · 프로토타입(최근접 중심)  운영 시스템이 안전 외 의도에 쓰는 방식과 같다.
  · 로지스틱 회귀            지도 학습. 소량 자료에서 과적합을 막기 위해 정규화를 둔다.

사용법:
  python finetuning/eval_classifier_baseline.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

TRAIN_CSVS = [ROOT / "data/eval/intent_eval_draft.csv",
              ROOT / "data/eval/intent_eval_emergency.csv"]
TEST_CSV = ROOT / "data/eval/intent_eval_testset.csv"


def load_train() -> tuple[list[str], np.ndarray]:
    texts, y = [], []
    for path in TRAIN_CSVS:
        for r in csv.DictReader(path.open(encoding="utf-8-sig")):
            utt = (r.get("발화") or "").strip()
            if not utt:
                continue
            lab = (r.get("확정라벨") or r.get("초벌라벨") or "").strip()
            texts.append(utt)
            y.append(1 if lab == "EMERGENCY" else 0)
    return texts, np.array(y)


def load_test() -> tuple[list[str], np.ndarray]:
    texts, y = [], []
    for r in csv.DictReader(TEST_CSV.open(encoding="utf-8-sig")):
        utt = (r.get("발화") or "").strip()
        if not utt:
            continue
        texts.append(utt)
        y.append(1 if (r.get("정답") or "").strip() == "EMERGENCY" else 0)
    return texts, np.array(y)


def report(name: str, y: np.ndarray, pred: np.ndarray) -> dict:
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * rec * prec / (rec + prec) if rec + prec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    print(f"   {name:22} 재현율 {rec:6.1%}  정밀도 {prec:6.1%}  F1 {f1:.3f}  오탐률 {fpr:6.1%}")
    return {"recall": rec, "precision": prec, "f1": f1, "fpr": fpr,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def main() -> None:
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from sklearn.linear_model import LogisticRegression

    from app.config import settings

    xs, ys = load_train()
    xt, yt = load_test()
    print(f"학습 {len(xs)}건(응급 {int(ys.sum())}) / 평가 {len(xt)}건(응급 {int(yt.sum())})")

    print(f"임베딩 모델: {settings.EMBEDDING_MODEL}")
    emb = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL,
                                model_kwargs={"device": "cpu"})

    t0 = time.time()
    Es = np.asarray(emb.embed_documents(xs), dtype=np.float32)
    t_train_emb = time.time() - t0
    t0 = time.time()
    Et = np.asarray(emb.embed_documents(xt), dtype=np.float32)
    t_test_emb = time.time() - t0
    print(f"임베딩 완료 (차원 {Es.shape[1]}), 평가 {len(xt)}건에 {t_test_emb:.1f}초 "
          f"= 발화당 {t_test_emb / len(xt) * 1000:.1f}ms (CPU)")

    def norm(a):
        return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)

    Ns, Nt = norm(Es), norm(Et)
    out = {}

    # ── ① 프로토타입(최근접 중심) ──
    # 운영 시스템이 안전 외 의도에 쓰는 방식. 응급/비응급 중심 벡터와의 유사도 비교.
    c_pos = Ns[ys == 1].mean(axis=0)
    c_neg = Ns[ys == 0].mean(axis=0)
    c_pos /= np.linalg.norm(c_pos)
    c_neg /= np.linalg.norm(c_neg)
    pred_proto = (Nt @ c_pos > Nt @ c_neg).astype(int)
    print("\n평가셋 90건 결과")
    out["prototype"] = report("프로토타입(최근접 중심)", yt, pred_proto)

    # ── ② 로지스틱 회귀 ──
    # 응급이 비응급보다 훨씬 적으므로 class_weight로 불균형을 보정한다.
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    clf.fit(Ns, ys)
    out["logreg"] = report("로지스틱 회귀", yt, clf.predict(Nt))

    # 재현율을 우선하는 운용을 가정한 문턱 조정도 함께 본다.
    proba = clf.predict_proba(Nt)[:, 1]
    for th in (0.3, 0.2):
        out[f"logreg@{th}"] = report(f"로지스틱 회귀 (문턱 {th})", yt, (proba >= th).astype(int))

    outp = ROOT / "finetuning/output/intent_domain/classifier-baseline.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps({
        "embedding_model": settings.EMBEDDING_MODEL,
        "n_train": len(xs), "n_test": len(xt),
        "ms_per_utterance_cpu": t_test_emb / len(xt) * 1000,
        "results": out,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n💾 저장: {outp}")


if __name__ == "__main__":
    main()
