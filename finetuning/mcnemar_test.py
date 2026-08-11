"""문항별 결과로 McNemar 검정을 수행한다.

같은 문항을 같은 순서·같은 디코딩으로 푼 대응표본이므로, 두 모델의 정확도 차이는
독립 표본 검정이 아니라 불일치 쌍(discordant pairs)에 대한 이항검정으로 봐야 한다.

  b = A만 맞힌 문항 수, c = B만 맞힌 문항 수
  H0: 두 모델의 오답 성향이 같다 (b, c ~ Binomial(b+c, 0.5))

표본이 작을 수 있으므로 카이제곱 근사 대신 정확 이항검정을 쓴다.

사용법:
  python finetuning/mcnemar_test.py --dir finetuning/output/benchmark_results_gemma4 \
      --pairs gemma4-e2b-base:gemma4-e2b-counseling gemma4-e2b-base:gemma4-e2b-alllayer
"""
import argparse
import json
from math import comb
from pathlib import Path


def exact_binom_two_sided(b: int, c: int) -> float:
    """P(|불일치 편차| ≥ 관측치), p=0.5 양측 정확검정."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def load(dirpath: Path, label: str) -> dict:
    f = dirpath / f"detail_{label}.json"
    if not f.exists():
        raise SystemExit(f"없음: {f}")
    return json.loads(f.read_text())["details"]


def compare(a: dict, b: dict, la: str, lb: str) -> None:
    print(f"\n{'=' * 78}")
    print(f"McNemar: {la}  vs  {lb}")
    print(f"{'=' * 78}")
    header = f"{'benchmark':<18}{'n':>6}{la[-14:]:>16}{lb[-14:]:>16}{'b':>6}{'c':>6}{'p':>10}"
    print(header)
    print("-" * len(header))

    tot_b = tot_c = tot_n = tot_ha = tot_hb = 0
    for name in a:
        if name not in b:
            continue
        # 문항 인덱스로 정렬해 대응시킨다 (오류 문항은 양쪽 모두 있어야 포함).
        ma = {x["i"]: x for x in a[name]}
        mb = {x["i"]: x for x in b[name]}
        common = sorted(set(ma) & set(mb))
        n = len(common)
        if n == 0:
            continue
        ha = sum(ma[i]["ok"] for i in common)
        hb = sum(mb[i]["ok"] for i in common)
        nb = sum(1 for i in common if ma[i]["ok"] and not mb[i]["ok"])   # A만 정답
        nc = sum(1 for i in common if mb[i]["ok"] and not ma[i]["ok"])   # B만 정답
        p = exact_binom_two_sided(nb, nc)
        star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
        print(f"{name:<18}{n:>6}{ha / n * 100:>15.1f}%{hb / n * 100:>15.1f}%"
              f"{nb:>6}{nc:>6}{p:>9.2g} {star}")
        tot_b += nb
        tot_c += nc
        tot_n += n
        tot_ha += ha
        tot_hb += hb

    p = exact_binom_two_sided(tot_b, tot_c)
    star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
    print("-" * len(header))
    print(f"{'전체(pooled)':<18}{tot_n:>6}{tot_ha / tot_n * 100:>15.1f}%"
          f"{tot_hb / tot_n * 100:>15.1f}%{tot_b:>6}{tot_c:>6}{p:>9.2g} {star}")
    delta = (tot_hb - tot_ha) / tot_n * 100
    print(f"\n  Δ(={lb} − {la}) = {delta:+.2f}pp   "
          f"불일치 {tot_b + tot_c}쌍 중 {lb} 우세 {tot_c}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--pairs", nargs="+", required=True,
                    help="labelA:labelB 형태")
    args = ap.parse_args()

    d = Path(args.dir)
    cache: dict[str, dict] = {}
    for pair in args.pairs:
        la, lb = pair.split(":")
        for lab in (la, lb):
            cache.setdefault(lab, load(d, lab))
        compare(cache[la], cache[lb], la, lb)

    print("\n* p<0.05  ** p<0.01  *** p<0.001 (양측 정확 이항검정)")


if __name__ == "__main__":
    main()
