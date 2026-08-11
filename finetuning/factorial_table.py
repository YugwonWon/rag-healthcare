"""2×2 요인설계(모델 계열 × LoRA 레이어 범위) 결과표를 만든다.

summary_*.json을 읽어 벤치마크별·전체 정확도와 베이스 대비 변화량을 정리한다.
McNemar 유의성은 mcnemar_test.py가 별도로 담당한다(문항별 대응이 필요하므로).

사용법:
  python finetuning/factorial_table.py
  python finetuning/factorial_table.py --md      # 논문/문서 붙여넣기용 마크다운
"""
import argparse
import json
from pathlib import Path

DIR = Path("finetuning/output/benchmark_results_gemma4")

# (표시 이름, 라벨) — 각 모델의 base / top16 / all-layer
CELLS = [
    ("Gemma-4 E2B", "base", "gemma4-e2b-base"),
    ("Gemma-4 E2B", "top16", "gemma4-e2b-counseling"),
    ("Gemma-4 E2B", "all", "gemma4-e2b-alllayer"),
    ("Kanana 2.1B", "base", "kanana-mlx-base"),
    ("Kanana 2.1B", "top16", "kanana-mlx-top16"),
    ("Kanana 2.1B", "all", "kanana-mlx-alllayer"),
]

ORDER = ["kobest_boolq", "kobest_copa", "kobest_hellaswag", "kobest_sentineg",
         "klue_nli", "haerae", "kmmlu", "nsmc"]


def load(label: str):
    f = DIR / f"summary_{label}.json"
    if not f.exists():
        return None
    j = json.loads(f.read_text())
    acc = {r["benchmark"]: r["accuracy"] for r in j["results"]}
    # 전체 평균은 벤치마크 단순 평균이 아니라 문항 가중 평균으로도 함께 본다.
    tot_c = sum(r["correct"] for r in j["results"])
    tot_n = sum(r["total"] for r in j["results"])
    return {"acc": acc, "macro": j["average"], "micro": tot_c / tot_n, "n": tot_n}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", action="store_true", help="마크다운 표로 출력")
    args = ap.parse_args()

    data = {(m, s): load(l) for m, s, l in CELLS}
    missing = [f"{m}/{s}" for (m, s), v in data.items() if v is None]
    if missing:
        print(f"⚠ 아직 없는 조건: {', '.join(missing)}\n")

    for model in ("Gemma-4 E2B", "Kanana 2.1B"):
        base = data.get((model, "base"))
        if base is None:
            continue
        print(f"\n{'=' * 72}")
        print(f"{model}  — 베이스 대비 변화 (pp)")
        print(f"{'=' * 72}")
        cols = [s for s in ("top16", "all") if data.get((model, s))]
        head = f"{'benchmark':<18}{'base':>9}" + "".join(
            f"{s:>10}{'Δ':>8}" for s in cols)
        print(head)
        print("-" * len(head))
        for b in ORDER:
            if b not in base["acc"]:
                continue
            row = f"{b:<18}{base['acc'][b] * 100:>8.1f}%"
            for s in cols:
                a = data[(model, s)]["acc"].get(b)
                row += f"{a * 100:>9.1f}%{(a - base['acc'][b]) * 100:>+8.1f}"
            print(row)
        print("-" * len(head))
        for key, name in (("macro", "평균(벤치마크)"), ("micro", "평균(문항가중)")):
            row = f"{name:<18}{base[key] * 100:>8.1f}%"
            for s in cols:
                v = data[(model, s)][key]
                row += f"{v * 100:>9.1f}%{(v - base[key]) * 100:>+8.1f}"
            print(row)

    if not args.md:
        return

    # ── 논문용 마크다운 ──
    print("\n\n### 2×2 요인설계 — 문항가중 평균 정확도\n")
    print("| 모델 | 베이스 | 상위 16레이어 | 전체 레이어 |")
    print("|---|---|---|---|")
    for model in ("Gemma-4 E2B", "Kanana 2.1B"):
        cells = []
        base = data.get((model, "base"))
        for s in ("base", "top16", "all"):
            d = data.get((model, s))
            if d is None:
                cells.append("—")
            elif s == "base":
                cells.append(f"{d['micro'] * 100:.1f}%")
            else:
                cells.append(f"{d['micro'] * 100:.1f}% ({(d['micro'] - base['micro']) * 100:+.2f}pp)")
        print(f"| {model} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
