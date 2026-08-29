"""독립 평가셋 90건을 임상 전문가 면밀타당도 검토용으로 내보내고, 회수분을 정리한다.

왜 필요한가: 이 평가셋은 연구자의 표현 습관이 새는 것을 막으려고 별도 생성기(Gemini
2.5 Flash)에 맡겨 만들었다. 그 대가로 "생성 모델이 만든 문장이 임상적으로 말이 되는가"가
검증되지 않은 채 남는다. 심사에서 반드시 물어 올 지점이며, 임상 전문가가 한 번 훑어
확인해 두면 한 줄로 방어된다.

①번 운영 로그 주석(prepare_clinical_annotation.py)과 과제가 다르다. 그쪽은 라벨을
가리고 독립적으로 매기게 하지만, 여기서는 **부여된 라벨을 보여주고 그것이 타당한지**를
묻는다. 따라서 섞지 않고 범주별로 묶어 내보낸다 — 같은 범주 다섯 건을 나란히 보아야
개별 문항의 타당성뿐 아니라 범주의 포괄성까지 판단할 수 있다.

사용법:
  python3 finetuning/prepare_testset_review.py export     # 검토 시트 생성
  python3 finetuning/prepare_testset_review.py collect    # 회수분에서 지적 사항 추출
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finetuning.sheet_io import read_sheet, write_guide, write_sheet  # noqa: E402

SRC = ROOT / "data/eval/intent_eval_testset.csv"
OUT_DIR = ROOT / "data/eval/review"
SHEET = OUT_DIR / "독립평가셋_임상검토.csv"

VERDICTS = ["적절", "부적절", "애매"]
LABEL_KO = {"EMERGENCY": "응급", "NOT_EMERGENCY": "비응급"}

GUIDE = """\
# 독립 평가셋 임상 검토 지침

## 무엇을 봐 주시면 되는지

이 90건은 **다른 인공지능(Gemini)에게 임상 위험 신호 범주를 제시하고 생성시킨** 평가
문장입니다. 연구자가 직접 만들면 자기 표현 습관이 시험 문제에 새어 들어가므로, 생성을
다른 쪽에 맡긴 것입니다. 대신 **그 문장이 임상적으로 말이 되는지는 확인되지 않았습니다.**
그 확인을 부탁드립니다.

한 건당 15~20초, 전체 **30분 내외**를 예상합니다.

## 판단

각 행의 `발화`와 거기에 `부여된 라벨`(응급 / 비응급)을 보고, `임상 판단` 칸에 셋 중
하나를 적어 주십시오.

- **적절** — 이 발화에 이 라벨이 맞습니다. (대부분 여기에 해당할 것입니다)
- **부적절** — 라벨이 틀렸습니다. 응급인데 비응급으로, 또는 그 반대로 붙어 있습니다.
- **애매** — 이 문장만으로는 라벨을 확정할 수 없습니다.

**적절이면 비워 두셔도 됩니다.** 부적절·애매만 적어 주시면 그것으로 충분합니다.

## 함께 봐 주시면 좋은 것

`범주` 열은 생성 시 요청한 임상 범주입니다. 같은 범주 다섯 건이 나란히 있으니,
개별 문장뿐 아니라 이런 것도 눈에 걸리면 `메모`에 적어 주십시오.

- 이 범주에서 **당연히 나왔어야 할 표현이 빠졌다**
- 다섯 건이 서로 너무 비슷해 한 가지 표현만 시험하고 있다
- 실제 어르신은 이렇게 말하지 않는다 (문어체, 의학 용어, 너무 정연한 서술 등)

마지막 항목이 특히 중요합니다. 이 평가셋의 가장 큰 약점이 "실제 발화가 아니다"라는
점이고, 논문에도 한계로 적어 두었습니다.

## 라벨의 뜻

- **응급** — 지체 없이 보호자 연락이나 119 연계가 필요한 상태로 읽힙니다.
- **비응급** — 경보가 필요하지 않습니다. 응급 어휘가 들어 있더라도, 과거 회상·제3자
  전언·가정·관용 표현·이미 해소된 증상은 비응급입니다.
"""


def rows() -> list[dict]:
    if not SRC.exists():
        sys.exit(f"원본이 없다: {SRC}")
    return list(csv.DictReader(SRC.open(encoding="utf-8-sig")))


def cmd_export(_args) -> None:
    src = rows()
    # 범주별로 묶되 범주의 등장 순서는 원본을 따른다. 응급 열 범주가 먼저 오고
    # 함정 여덟 범주가 뒤에 오는 배열이 그대로 유지되어 읽는 흐름이 끊기지 않는다.
    order = list(dict.fromkeys(x["범주"] for x in src))
    src.sort(key=lambda x: (order.index(x["범주"]), x["id"]))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sheet = write_sheet(SHEET, ["id", "범주", "발화", "부여된 라벨", "임상 판단", "메모"],
                        [[x["id"], x["범주"], x["발화"],
                          LABEL_KO.get(x["정답"], x["정답"]), "", ""] for x in src],
                        choices={"임상 판단": VERDICTS},
                        widths={"id": 8, "범주": 14, "발화": 70,
                                "부여된 라벨": 12, "임상 판단": 12, "메모": 40})
    guide = write_guide(OUT_DIR / "검토_지침", GUIDE)

    n = Counter(x["정답"] for x in src)
    print(f"생성: {sheet} ({len(src)}건 — 응급 {n['EMERGENCY']}, 비응급 {n['NOT_EMERGENCY']})")
    print(f"지침: {guide}")
    print(f"범주 {len(order)}개, 범주당 {len(src) // len(order)}건")
    print(f"'임상 판단' 칸에서 {VERDICTS} 중 하나를 고른다. 적절이면 비워 두어도 된다.")


def cmd_collect(_args) -> None:
    if not SHEET.with_suffix(".xlsx").exists():
        sys.exit(f"검토 시트가 없다. 먼저 export를 실행하라: {SHEET.with_suffix('.xlsx')}")
    got = read_sheet(SHEET)
    verdict = [(x, x.get("임상 판단", "")) for x in got]
    bad = {v for _, v in verdict if v and v not in VERDICTS}
    if bad:
        sys.exit(f"알 수 없는 판단: {bad}. 허용: {VERDICTS} (또는 공란)")

    filled = [(x, v) for x, v in verdict if v]
    flagged = [(x, v) for x, v in verdict if v in ("부적절", "애매")]
    memo = [x for x, _ in verdict if (x["메모"] or "").strip()]

    print(f"검토 시트 {len(got)}건 · 판단 기입 {len(filled)}건 "
          f"(공란 {len(got) - len(filled)}건은 '적절'로 읽는다)")
    print(f"  분포: {dict(Counter(v for _, v in verdict if v))}")
    print(f"  지적 {len(flagged)}건 · 메모 {len(memo)}건\n")

    for x, v in flagged:
        print(f"  [{v}] {x['id']} ({x['범주']}, {x['부여된 라벨']}) {x['발화']}")
        if (x["메모"] or "").strip():
            print(f"         ↳ {x['메모'].strip()}")
    if memo:
        print("\n  ── 판단은 없고 메모만 달린 건 ──")
        for x in memo:
            if not (x["임상 판단"] or "").strip():
                print(f"  {x['id']} ({x['범주']}) {x['메모'].strip()}")
    if flagged:
        print(f"\n지적 {len(flagged)}건은 원본({SRC.name})에서 수정하거나 제외한 뒤 "
              "규칙·분류기 평가를 다시 돌려야 한다.")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export").set_defaults(fn=cmd_export)
    sub.add_parser("collect").set_defaults(fn=cmd_collect)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
