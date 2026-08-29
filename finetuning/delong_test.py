"""같은 문항을 푼 두 조건의 AUROC 차이를 대응표본으로 검정한다 (DeLong 1988).

왜 필요한가: 응급 32문항 위에서 AUROC 하나의 95% 신뢰구간은 폭이 ±0.09에 이른다.
그런데 이 연구가 주장하는 변화량은 0.004에서 0.077 사이여서, 개별 구간을 겹쳐
보는 방식으로는 아무것도 말할 수 없다. 특히 "적응해도 판별 능력은 그대로였다"는
주장은 차이가 없다는 주장이므로, 검정 없이는 '차이가 없음'과 '차이를 찾지 못함'이
구별되지 않는다.

18개 조건이 모두 같은 387문항을 같은 순서로 풀었으므로 두 조건의 AUROC는 대응
표본이다. DeLong의 방법은 AUROC를 Mann-Whitney 통계량으로 보고 각 표본의
기여분(placement value)에서 두 추정량의 공분산을 직접 구하므로, 차이의 분산이
개별 분산의 합보다 작아진다. 상관이 높을수록 더 작아진다.

동점 처리: midrank를 쓴다. 로짓이 같은 값으로 묶이는 경우가 실제로 있어서
단순 부등호로 세면 AUROC가 어긋난다.

사용법:
  python finetuning/delong_test.py                # 표 2의 모든 적응 대비
  python finetuning/delong_test.py --selfcheck
"""
from __future__ import annotations

import argparse
import json
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SCORES = ROOT / "finetuning/output/intent_domain_scores"
EMG_LETTER = "C"
ORDER = ["kanana", "gemma4-e2b", "exaone4-1.2b", "qwen3-1.7b", "llama32-3b",
         "hyperclovax-1.5b"]
COND = ["base", "half", "all"]


def load_margin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(응급 여유도, 정답) — analyze_discrimination과 같은 정의를 쓴다."""
    d = json.loads(path.read_text(encoding="utf-8"))
    m, y = [], []
    for x in d["items"]:
        sc = x.get("scores")
        if not sc:
            continue
        m.append(sc[EMG_LETTER] - max(v for k, v in sc.items() if k != EMG_LETTER))
        y.append(1 if x["gold"] == "EMERGENCY" else 0)
    return np.array(m, dtype=float), np.array(y, dtype=int)


def midrank(x: np.ndarray) -> np.ndarray:
    """동점에 평균 순위를 준다. 동점을 무시하면 AUROC가 체계적으로 어긋난다."""
    order = np.argsort(x, kind="mergesort")
    s = x[order]
    r = np.empty(len(x), dtype=float)
    i = 0
    while i < len(s):
        j = i
        while j < len(s) - 1 and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    out = np.empty(len(x), dtype=float)
    out[order] = r
    return out


def delong(scores: list[np.ndarray], y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """여러 조건의 AUROC와 그 공분산 행렬을 한 번에 구한다.

    각 표본의 placement value(V10, V01)를 만들고 그 표본공분산으로 AUROC의
    공분산을 얻는다. 같은 문항을 공유하므로 조건 간 공분산이 0이 아니다.
    """
    pos = [s[y == 1] for s in scores]
    neg = [s[y == 0] for s in scores]
    m, n, k = len(pos[0]), len(neg[0]), len(scores)

    v10 = np.empty((k, m))
    v01 = np.empty((k, n))
    auc = np.empty(k)
    for r in range(k):
        tx, ty = midrank(pos[r]), midrank(neg[r])
        txy = midrank(np.concatenate([pos[r], neg[r]]))
        v10[r] = (txy[:m] - tx) / n
        v01[r] = 1.0 - (txy[m:] - ty) / m
        auc[r] = (txy[:m].sum() - m * (m + 1) / 2) / (m * n)

    s10 = np.cov(v10, ddof=1).reshape(k, k)
    s01 = np.cov(v01, ddof=1).reshape(k, k)
    return auc, s10 / m + s01 / n


def compare(a: np.ndarray, b: np.ndarray, y: np.ndarray) -> dict:
    """조건 a와 b의 AUROC 차이에 대한 z 검정. 양측 p를 돌려준다."""
    auc, cov = delong([a, b], y)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    diff = float(auc[0] - auc[1])
    se = sqrt(var) if var > 0 else 0.0
    z = diff / se if se > 0 else 0.0
    p = erfc(abs(z) / sqrt(2))                  # 양측
    return {"auc_a": float(auc[0]), "auc_b": float(auc[1]), "diff": diff,
            "se": se, "z": z, "p": p,
            "ci": (diff - 1.96 * se, diff + 1.96 * se),
            "r": float(cov[0, 1] / sqrt(cov[0, 0] * cov[1, 1])) if cov[0, 0] * cov[1, 1] > 0 else float("nan")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="finetuning/output/delong.json")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        _selfcheck()
        return

    res = {}
    print(f"{'모델':16s} {'대비':12s} {'AUROC':>16s} {'Δ':>8s} {'95% CI':>18s} {'p':>9s}")
    print("─" * 88)
    for model in ORDER:
        loaded = {}
        for c in COND:
            p = SCORES / f"{model}-{c}.json"
            if p.exists():
                loaded[c] = load_margin(p)
        if "base" not in loaded:
            print(f"{model:16s} 기준선 없음 — 건너뜀")
            continue
        _, y = loaded["base"]
        for c in ("half", "all"):
            if c not in loaded:
                continue
            r = compare(loaded[c][0], loaded["base"][0], y)
            res[f"{model}-{c}"] = r
            star = "*" if r["p"] < 0.05 else " "
            print(f"{model:16s} {c + ' vs base':12s} "
                  f"{r['auc_b']:.3f}→{r['auc_a']:.3f} {r['diff']:+8.3f} "
                  f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] {r['p']:8.3f}{star}")
    print("─" * 88)
    sig = sum(1 for v in res.values() if v["p"] < 0.05)
    print(f"12개 적응 대비 중 p<0.05: {sig}건")
    print(f"대응표본 상관 r 중앙값: {np.median([v['r'] for v in res.values()]):.3f}")

    out = ROOT / a.out
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out}")


def _selfcheck() -> None:
    rng = np.random.default_rng(20260812)
    y = np.array([1] * 32 + [0] * 355)

    # 완전히 같은 점수 → 차이 0, 상관 1, p = 1
    s = rng.normal(size=387)
    r = compare(s, s.copy(), y)
    assert abs(r["diff"]) < 1e-12 and r["p"] > 0.99, r

    # AUROC가 알려진 값과 맞는가 — 완전 분리면 1.0
    perfect = np.where(y == 1, 10.0, 0.0)
    auc, _ = delong([perfect], y)
    assert abs(auc[0] - 1.0) < 1e-12, auc

    # 동점 절반 처리: 모두 같은 값이면 0.5
    auc, _ = delong([np.zeros(387)], y)
    assert abs(auc[0] - 0.5) < 1e-12, auc

    # 대응표본의 이득: 상관된 두 점수의 차이 SE는 독립 가정보다 작아야 한다
    base = rng.normal(size=387) + y * 1.2
    corr = base + rng.normal(scale=0.2, size=387)          # 강한 상관
    indep = rng.normal(size=387) + y * 1.2                 # 무상관
    rc, ri = compare(corr, base, y), compare(indep, base, y)
    assert rc["se"] < ri["se"], (rc["se"], ri["se"])
    assert rc["r"] > ri["r"]

    # 실제로 더 좋은 점수는 유의하게 잡혀야 한다
    strong = rng.normal(size=387) + y * 3.0
    weak = rng.normal(size=387) + y * 0.3
    assert compare(strong, weak, y)["p"] < 0.01
    print("자기 점검 통과")


if __name__ == "__main__":
    sys.exit(main())
