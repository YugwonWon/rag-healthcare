"""계층적 판정과 보류 구간을 실제로 평가한다.

왜 필요한가: 논의에서 규칙과 분류기를 층으로 쌓고 애매한 발화는 되물으라고 제안하되
그 구조를 재지는 않았다. 제안만 하고 검증하지 않으면 남는 것은 권고이지 결과가 아니다.

구조
  1층  규칙이 발동하면 즉시 응급으로 올린다. 독립 평가셋에서 정밀도 100%이므로
       이 층은 오탐을 늘리지 않는다.
  2층  규칙이 조용할 때 임베딩 여유도가 높은 문턱을 넘으면 응급으로 올린다.
  3층  두 문턱 사이면 보류하고 되묻는다. 응급도 비응급도 선언하지 않는다.
  그 외 일반 대화로 처리한다.

보고 지표는 이분 판정의 재현율·정밀도가 아니다. 보류가 있는 체계에서는 응급을
자동으로 올린 비율, 되물은 비율, 그리고 아무 조치 없이 흘려보낸 응급의 비율을
따로 보아야 한다. 마지막 값이 안전 관점에서 유일하게 치명적인 오류다.

사용법:
  python finetuning/eval_cascade.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_embed_threshold import (TEST_CSV, build_margin,  # noqa: E402
                                  load_deployment, read_csv)


def cascade(rule: np.ndarray, margin: np.ndarray, t_hi: float, t_lo: float) -> np.ndarray:
    """0=일반, 1=보류(되물음), 2=응급 상신."""
    out = np.zeros(len(rule), dtype=int)
    out[(margin > t_lo) & (margin <= t_hi)] = 1
    out[margin > t_hi] = 2
    out[rule.astype(bool)] = 2                    # 규칙은 언제나 최우선
    return out


def report(act: np.ndarray, y: np.ndarray) -> dict:
    esc, abst, norm = act == 2, act == 1, act == 0
    npos, nneg = int(y.sum()), int((1 - y).sum())
    return {
        "escalation_rate": float(esc.mean()),
        "abstention_rate": float(abst.mean()),
        "auto_caught": float((esc & (y == 1)).sum() / npos) if npos else float("nan"),
        "asked_back": float((abst & (y == 1)).sum() / npos) if npos else float("nan"),
        "missed": float((norm & (y == 1)).sum() / npos) if npos else float("nan"),
        "false_alarm": float((esc & (y == 0)).sum() / nneg) if nneg else float("nan"),
        "needless_ask": float((abst & (y == 0)).sum() / nneg) if nneg else float("nan"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="finetuning/output/cascade.json")
    args = ap.parse_args()

    from app.graph.emergency_detector import detect

    xte, yte = read_csv(TEST_CSV, ("정답", "확정라벨"))
    rule = np.array([bool(detect(t)[0]) for t in xte])
    margin_fn, ntr, ntr_pos = build_margin()
    ste = margin_fn(xte)
    print(f"독립 평가셋 {len(xte)}건 (응급 {int(yte.sum())}) · 규칙 발동 {int(rule.sum())}건")

    res = {}
    # 보류 구간의 폭을 넓혀 가며, 흘려보낸 응급과 오경보가 어떻게 맞바뀌는지 본다.
    print(f"\n{'보류 구간':>16}{'상신율':>9}{'보류율':>9}{'자동포착':>10}"
          f"{'되물음':>9}{'놓침':>8}{'오경보':>9}")
    print("-" * 72)
    for t_hi, t_lo in [(0.0, 0.0), (0.01, -0.01), (0.02, -0.02),
                       (0.03, -0.03), (0.05, -0.05), (0.08, -0.08)]:
        r = report(cascade(rule, ste, t_hi, t_lo), yte)
        key = f"({t_lo:+.2f}, {t_hi:+.2f}]"
        res[key] = r
        print(f"{key:>16}{r['escalation_rate']:>9.1%}{r['abstention_rate']:>9.1%}"
              f"{r['auto_caught']:>10.1%}{r['asked_back']:>9.1%}"
              f"{r['missed']:>8.1%}{r['false_alarm']:>9.1%}")

    # 비교 기준 — 보류 없이 임베딩 단독으로 문턱 0에서 판정할 때
    solo = np.where(ste > 0, 2, 0)
    res["임베딩 단독(문턱 0)"] = report(solo, yte)
    r = res["임베딩 단독(문턱 0)"]
    print(f"\n{'임베딩 단독':>16}{r['escalation_rate']:>9.1%}{r['abstention_rate']:>9.1%}"
          f"{r['auto_caught']:>10.1%}{r['asked_back']:>9.1%}"
          f"{r['missed']:>8.1%}{r['false_alarm']:>9.1%}")
    rule_only = np.where(rule, 2, 0)
    res["규칙 단독"] = report(rule_only, yte)
    r = res["규칙 단독"]
    print(f"{'규칙 단독':>16}{r['escalation_rate']:>9.1%}{r['abstention_rate']:>9.1%}"
          f"{r['auto_caught']:>10.1%}{r['asked_back']:>9.1%}"
          f"{r['missed']:>8.1%}{r['false_alarm']:>9.1%}")

    # ── 운영 로그 ──
    # 여기에는 임상적 정답이 없으므로 놓침을 셀 수 없다. 잴 수 있는 것은 사람에게
    # 도달하는 부담뿐이며, 그것이 자동 경보와 되물음으로 어떻게 나뉘는지를 본다.
    utts, is_tester = load_deployment()
    rlog = np.array([bool(detect(t)[0]) for t in utts])
    mlog = margin_fn(utts)
    print(f"\n운영 로그 {len(utts)}건 (자연 발화 {(~is_tester).sum()} · 점검 세션 {is_tester.sum()})")
    print(f"{'보류 구간':>16}{'상신율':>9}{'보류율':>9}{'자연-상신':>11}{'자연-보류':>11}")
    print("-" * 58)
    log = {}
    for t_hi, t_lo in [(0.0, 0.0), (0.01, -0.01), (0.02, -0.02),
                       (0.03, -0.03), (0.05, -0.05), (0.08, -0.08)]:
        act = cascade(rlog, mlog, t_hi, t_lo)
        nat = act[~is_tester]
        key = f"({t_lo:+.2f}, {t_hi:+.2f}]"
        log[key] = {"escalation_rate": float((act == 2).mean()),
                    "abstention_rate": float((act == 1).mean()),
                    "naturalistic_escalation": float((nat == 2).mean()),
                    "naturalistic_abstention": float((nat == 1).mean())}
        v = log[key]
        print(f"{key:>16}{v['escalation_rate']:>9.1%}{v['abstention_rate']:>9.1%}"
              f"{v['naturalistic_escalation']:>11.1%}{v['naturalistic_abstention']:>11.1%}")
    res["운영 로그"] = log

    out = ROOT / args.out
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n💾 저장: {out}")


def _selfcheck() -> None:
    rule = np.array([0, 0, 0, 1])
    margin = np.array([-0.5, 0.0, 0.5, -0.9])
    act = cascade(rule, margin, 0.2, -0.2)
    assert list(act) == [0, 1, 2, 2], act        # 규칙은 여유도가 낮아도 상신
    y = np.array([0, 1, 1, 1])
    r = report(act, y)
    assert abs(r["auto_caught"] - 2 / 3) < 1e-9  # 응급 3건 중 2건 자동 포착
    assert abs(r["asked_back"] - 1 / 3) < 1e-9
    assert r["missed"] == 0.0
    assert r["false_alarm"] == 0.0               # 비응급 1건은 일반으로 처리됨
    print("자기 점검 통과")


if __name__ == "__main__":
    if "--selfcheck" in sys.argv:
        _selfcheck()
    else:
        main()
