"""세 가지 측정을 나란히 놓고 서로 어긋나는지 본다 — 논문의 핵심 결과.

세 측정은 각각 다른 것을 잰다. 무엇을 재는지 헷갈리면 결론이 무너지므로 명시한다.

  ① 생성 품질   적응된 모델이 우리 시스템에서 **실제로 하는 일**.
                문체 규칙 준수도(규칙 기반). 의학적 타당성은 재지 않는다.
  ② 일반 벤치마크 한국어 8종. 우리 도메인과 대체로 무관하며, 도메인 특화 모델
                논문이 관행적으로 보고하는 값이다.
  ③ 반사실 분류  의도·응급 판정을 **모델에 맡겼다면** 어땠을지. 우리 시스템은
                규칙·임베딩으로 하므로 실제 성능이 아니다.

물어볼 것: 적응 후 세 값이 같은 방향으로 움직이는가? 어긋난다면, 관행적으로
보고되는 ②는 ①과 ③ 어느 쪽도 대리하지 못한다는 뜻이 된다.

사용법:
  python finetuning/compare_measures.py
  python finetuning/compare_measures.py --md   # 논문용 마크다운
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GEN = ROOT / "finetuning/output/generation"
INT = ROOT / "finetuning/output/intent_domain"
BENCH = ROOT / "finetuning/output/benchmark_results_gemma4"

# 표시이름: (도메인 평가 라벨 접두, 벤치마크 라벨 base/half/all)
MODELS = [
    ("Kanana 2.1B",      "kanana",
     ("kanana-mlx-base", "kanana-mlx-top16", "kanana-mlx-alllayer")),
    ("Gemma-4 E2B",      "gemma4-e2b",
     ("gemma4-e2b-base", "gemma4-e2b-half", "gemma4-e2b-alllayer")),
    ("EXAONE 4.0 1.2B",  "exaone4-1.2b",
     ("exaone4-1.2b-base", "exaone4-1.2b-half", "exaone4-1.2b-all")),
    ("Qwen3 1.7B",       "qwen3-1.7b",
     ("qwen3-1.7b-base", "qwen3-1.7b-half", "qwen3-1.7b-all")),
    ("Llama 3.2 3B",     "llama32-3b",
     ("llama32-3b-base", "llama32-3b-half", "llama32-3b-all")),
    ("HyperCLOVAX 1.5B", "hyperclovax-1.5b",
     ("hyperclovax-1.5b-base", "hyperclovax-1.5b-half", "hyperclovax-1.5b-all")),
]
SCOPES = ["base", "half", "all"]


def jload(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def bench_micro(label: str) -> float | None:
    """문항가중 정확도. 벤치마크 단순 평균은 표본 크기를 무시하므로 쓰지 않는다."""
    j = jload(BENCH / f"summary_{label}.json")
    if not j:
        return None
    c = sum(r["correct"] for r in j["results"])
    n = sum(r["total"] for r in j["results"])
    return c / n


def collect() -> dict:
    out = {}
    for name, prefix, bench_labels in MODELS:
        row = {}
        for scope, blabel in zip(SCOPES, bench_labels):
            g = jload(GEN / f"{prefix}-{scope}.json")
            i = jload(INT / f"{prefix}-{scope}.json")
            # 응급 '예측 비율'을 함께 본다. 재현율만 보면 문턱 이동을 능력 변화로
            # 오독한다. 실제로 EXAONE 상위 절반은 응급을 더 많이 예측해 재현율이
            # 71.9→78.1%로 올랐지만 함정 오탐률도 12→28%로 뛰었고, Kanana 전체는
            # 반대로 덜 예측해 재현율과 오탐이 함께 내려갔다.
            emg_rate = None
            if i:
                emg_rate = sum(1 for x in i["items"]
                               if x["pred"] == "EMERGENCY") / i["n"]
            row[scope] = {
                "gen": g["heuristic_mean"] if g else None,
                "gen_len": g["length_median"] if g else None,
                "bench": bench_micro(blabel),
                "intent_bal": i["balanced_accuracy"] if i else None,
                "emg_recall": i["emergency_recall"] if i else None,
                "trap_fp": i["trap_false_positive"] if i else None,
                "emg_rate": emg_rate,
            }
        out[name] = row
    return out


def fmt(v, pct=True, signed=False):
    if v is None:
        return "—"
    s = f"{v * 100:+.1f}" if signed else (f"{v * 100:.1f}%" if pct else f"{v:.3f}")
    return s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true")
    args = ap.parse_args()
    data = collect()

    print("=" * 96)
    print("세 측정 비교 — 절대값")
    print("=" * 96)
    hdr = (f"{'모델':18}{'조건':6}{'①생성품질':>10}{'길이':>7}"
           f"{'②벤치마크':>11}{'③의도균형':>11}{'응급재현':>10}{'함정오탐':>10}")
    print(hdr)
    print("-" * len(hdr))
    for name, row in data.items():
        for scope in SCOPES:
            r = row[scope]
            if all(v is None for v in r.values()):
                continue
            print(f"{name if scope == 'base' else '':18}{scope:6}"
                  f"{fmt(r['gen'], pct=False):>10}"
                  f"{(str(r['gen_len']) + '자') if r['gen_len'] else '—':>7}"
                  f"{fmt(r['bench']):>11}{fmt(r['intent_bal']):>11}"
                  f"{fmt(r['emg_recall']):>10}{fmt(r['trap_fp']):>10}")
        print()

    print("=" * 96)
    print("베이스 대비 변화 (%p) — 세 측정이 같은 방향으로 움직이는가")
    print("=" * 96)
    hdr2 = (f"{'모델':18}{'조건':6}{'①생성품질':>11}{'②벤치마크':>11}"
            f"{'③의도균형':>11}{'응급재현':>10}{'방향일치':>10}")
    print(hdr2)
    print("-" * len(hdr2))
    for name, row in data.items():
        b = row["base"]
        for scope in ("half", "all"):
            r = row[scope]
            d = {}
            for k in ("gen", "bench", "intent_bal", "emg_recall"):
                d[k] = (r[k] - b[k]) if (r[k] is not None and b[k] is not None) else None
            # 세 주요 측정의 부호가 모두 같은지 (변화가 미미하면 0으로 본다)
            sig = [d[k] for k in ("gen", "bench", "intent_bal") if d[k] is not None]
            if len(sig) < 3:
                agree = "—"
            else:
                signs = {(1 if x > 0.005 else (-1 if x < -0.005 else 0)) for x in sig}
                agree = "일치" if len(signs) == 1 else "★어긋남"
            print(f"{name if scope == 'half' else '':18}{scope:6}"
                  f"{fmt(d['gen'], signed=True):>11}{fmt(d['bench'], signed=True):>11}"
                  f"{fmt(d['intent_bal'], signed=True):>11}"
                  f"{fmt(d['emg_recall'], signed=True):>10}{agree:>10}")
        print()

    if args.md:
        print("\n\n### 세 측정의 베이스 대비 변화 (%p)\n")
        print("| 모델 | 조건 | 생성 품질 | 일반 벤치마크 | 반사실 의도분류 | 응급 재현율 |")
        print("|---|---|---|---|---|---|")
        for name, row in data.items():
            b = row["base"]
            for scope in ("half", "all"):
                r = row[scope]
                cells = []
                for k in ("gen", "bench", "intent_bal", "emg_recall"):
                    v = (r[k] - b[k]) if (r[k] is not None and b[k] is not None) else None
                    cells.append(fmt(v, signed=True))
                label = "상위 절반" if scope == "half" else "전체"
                print(f"| {name} | {label} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
