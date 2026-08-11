"""실사용 로그로 응급 판정 방법들을 비교한다.

왜 필요한가: 본 연구의 응급 평가셋은 합성 자료이며, 실제 발화의 분포를 반영한다는
보장이 없다. 운영 중 축적된 대화 로그는 표본이 작고 응급 사례가 희소하나, 합성
자료가 대신할 수 없는 두 가지를 준다. 하나는 실제 발화 분포에서의 오탐률이고,
다른 하나는 운영 규칙이 놓친 사례의 실물이다.

세 방법을 같은 로그에 적용한다.
  · 운영 규칙       현재 배포된 어휘 규칙 (intent_classifier)
  · 개선 규칙       임상 위험 신호 확장 + 문맥 제외 (emergency_detector)
  · 임베딩 분류기   문장 임베딩 위의 최근접 중심 (합성 387건으로 학습)

개인정보: 집계와 판정 결과만 산출하고 발화 원문은 파일로 저장하지 않는다. 검토가
필요한 불일치 사례는 화면에만 출력하며, 출력 여부를 인자로 통제한다.

사용법:
  python finetuning/eval_real_logs.py                 # 집계만
  python finetuning/eval_real_logs.py --show-disagree # 불일치 사례 확인용
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def load_logs() -> list[dict]:
    import psycopg2
    url = os.environ.get("DATABASE_URL")
    if not url:
        for line in (ROOT / ".env.local").read_text(encoding="utf-8").splitlines():
            if line.startswith("DATABASE_URL="):
                url = line.split("=", 1)[1].strip()
    conn = psycopg2.connect(url)
    cur = conn.cursor()
    cur.execute("""
        SELECT id, user_message, intent, intent_confidence, risk_level
        FROM conversation_logs
        WHERE user_message IS NOT NULL AND length(trim(user_message)) > 0
        ORDER BY id
    """)
    rows = [{"id": r[0], "utt": r[1].strip(), "intent": r[2],
             "conf": r[3], "risk": r[4]} for r in cur.fetchall()]
    cur.close(); conn.close()
    return rows


def load_train():
    """합성 387건 — 임베딩 분류기 학습용."""
    texts, y = [], []
    for p in [ROOT / "data/eval/intent_eval_draft.csv",
              ROOT / "data/eval/intent_eval_emergency.csv"]:
        for r in csv.DictReader(p.open(encoding="utf-8-sig")):
            utt = (r.get("발화") or "").strip()
            if not utt:
                continue
            lab = (r.get("확정라벨") or r.get("초벌라벨") or "").strip()
            texts.append(utt)
            y.append(1 if lab == "EMERGENCY" else 0)
    return texts, np.array(y)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show-disagree", action="store_true",
                    help="방법 간 판정이 갈린 발화를 화면에 출력한다(개인정보 주의)")
    ap.add_argument("--max-show", type=int, default=25)
    args = ap.parse_args()

    logs = load_logs()
    print(f"실사용 로그 {len(logs)}건")
    deployed_emg = [x for x in logs if x["intent"] == "emergency"]
    print(f"  운영 규칙이 응급으로 판정한 건수: {len(deployed_emg)}")

    # ── 개선 규칙 ──
    from app.graph.emergency_detector import detect
    for x in logs:
        x["improved"], x["why"] = detect(x["utt"])

    # ── 임베딩 분류기(최근접 중심) ──
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from app.config import settings
    print(f"  임베딩 모델: {settings.EMBEDDING_MODEL}")
    emb = HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL,
                                model_kwargs={"device": "cpu"})
    xs, ys = load_train()
    def norm(a):
        a = np.asarray(a, dtype=np.float32)
        return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    Ns = norm(emb.embed_documents(xs))
    Nl = norm(emb.embed_documents([x["utt"] for x in logs]))
    c_pos = Ns[ys == 1].mean(axis=0); c_pos /= np.linalg.norm(c_pos)
    c_neg = Ns[ys == 0].mean(axis=0); c_neg /= np.linalg.norm(c_neg)
    margin = Nl @ c_pos - Nl @ c_neg
    for x, m in zip(logs, margin):
        x["embed"] = bool(m > 0)
        x["margin"] = float(m)

    n = len(logs)
    print(f"\n{'방법':18}{'응급 판정':>10}{'비율':>8}")
    print("-" * 38)
    for name, key in [("운영 규칙", "deployed"), ("개선 규칙", "improved"),
                      ("임베딩 분류기", "embed")]:
        if key == "deployed":
            k = len(deployed_emg)
        else:
            k = sum(1 for x in logs if x[key])
        print(f"{name:18}{k:>10}{k / n:>8.1%}")

    # 운영 규칙이 놓쳤으나 다른 방법이 응급으로 본 사례 = 미탐 후보
    dep = {x["id"] for x in deployed_emg}
    cand_imp = [x for x in logs if x["improved"] and x["id"] not in dep]
    cand_emb = [x for x in logs if x["embed"] and x["id"] not in dep]
    both = [x for x in cand_imp if x["embed"]]
    print(f"\n운영 규칙이 놓쳤으나 다른 방법이 응급으로 판정한 건수")
    print(f"  개선 규칙만            {len(cand_imp)}건")
    print(f"  임베딩 분류기만        {len(cand_emb)}건")
    print(f"  두 방법 모두           {len(both)}건  ← 미탐 가능성이 가장 높은 후보")

    if args.show_disagree:
        print(f"\n[검토용] 두 방법 모두 응급으로 본 발화 (상위 {args.max_show}건, 여유도 순)")
        for x in sorted(both, key=lambda z: -z["margin"])[:args.max_show]:
            print(f"  · ({x['intent']}/{x['risk']}) {x['utt'][:70]}")
            print(f"      규칙근거: {x['why']}   임베딩 여유도: {x['margin']:+.3f}")
        print(f"\n[검토용] 운영 규칙이 응급으로 판정한 {len(deployed_emg)}건")
        for x in deployed_emg:
            print(f"  · [개선규칙 {'○' if x['improved'] else '×'}] "
                  f"[임베딩 {'○' if x['embed'] else '×'}] {x['utt'][:70]}")


if __name__ == "__main__":
    main()
