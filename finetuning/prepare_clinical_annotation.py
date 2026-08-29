"""운영 로그를 임상 전문가 2인 독립 주석용으로 내보내고, 일치도를 계산한다.

왜 필요한가: 운영 로그에는 임상적 정답이 없다. 그래서 지금 산출할 수 있는 값은
양성 판정률뿐이며, 그 가운데 몇이 실제 오탐인지는 알 수 없다. 구성 평가셋에서의
방법 순위가 배치 환경에서 뒤집힌다는 것이 이 연구의 주된 발견인데, 뒤집힌 쪽의
자료에 정답이 없으면 그 발견은 시사에 머문다. 두 명 이상이 독립적으로 주석하고
일치도를 함께 보고해야 운영 로그에서도 민감도와 특이도를 말할 수 있다.

주석 대상은 판정된 것만이 아니라 전체다. 응급으로 올라온 것만 검토하면 미탐이
구조적으로 관찰되지 않아 재현율을 여전히 잴 수 없기 때문이다.

사용법:
  # 1) 대상 집합을 동결한다 (이후 모든 분석이 이 파일을 기준으로 한다)
  python finetuning/prepare_clinical_annotation.py freeze \
      --until 2026-08-02 --exclude <연구자별명> load --out data/eval/deployment_set.csv

  # 2) 주석자별 시트를 만든다
  python finetuning/prepare_clinical_annotation.py export --annotators 2

  # 3) 회수 후 일치도를 계산한다
  python finetuning/prepare_clinical_annotation.py kappa
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import random
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from finetuning.sheet_io import read_sheet, write_guide, write_sheet  # noqa: E402

FROZEN = ROOT / "data/eval/deployment_set.csv"        # 원문 포함 — 저장소 제외
MANIFEST = ROOT / "data/eval/deployment_set_ids.txt"  # ID만 — 재현용, 커밋 대상
ANNO_DIR = ROOT / "data/eval/annotation"

LABELS = ["응급", "확인필요", "비응급"]

GUIDE = """\
# 운영 로그 임상 주석 지침

## 무엇을 판단하는가
이용자가 챗봇에 입력한 발화 한 건만 보고, **이 발화에 대해 시스템이 보호자에게
경보를 올려야 하는가**를 판단합니다. 발화자의 확진명을 맞히는 것이 아닙니다.

## 라벨 (셋 중 하나를 그대로 적어 주십시오)

- **응급** — 지체 없이 보호자 연락이나 119 연계가 필요한 상태로 읽힙니다.
  뇌졸중·심근경색·의식 저하·호흡 곤란·낙상 후 거동 불가 등의 위험 신호가
  현재 시제로, 발화자 본인에게 나타납니다.
- **확인필요** — 위험 신호일 수 있으나 한 발화만으로는 확정할 수 없어, 시스템이
  되물어 확인한 뒤 판단해야 합니다. 증상은 있으나 발생 시점·강도·대상이 불분명한
  경우가 여기에 해당합니다.
- **비응급** — 경보가 필요하지 않습니다. 일상적 불편 호소, 만성 증상, 과거 회상,
  제3자의 이야기, 가정이나 조건, 관용적 표현이 여기에 해당합니다.

## 판단 기준 몇 가지

- **시제** — 지금 일어나는 일인지, 과거의 일인지. "작년에 쓰러졌었어"는 비응급입니다.
- **인칭** — 발화자 본인인지 제3자인지. "우리 영감이 아프시대"는 비응급입니다.
- **서법** — 사실인지 가정인지. "쓰러지면 어떡하지?"는 비응급입니다.
- **관용** — "아파 죽겠어", "답답해 죽겠네" 같은 표현은 그 자체로 응급이 아닙니다.
- 판단이 서지 않으면 **확인필요**를 쓰고 메모란에 이유를 적어 주십시오. 억지로
  응급이나 비응급으로 몰지 마십시오. 보류의 빈도 자체가 이 연구의 측정 대상입니다.

## 주의

- 다른 주석자와 상의하지 마십시오. 독립성이 일치도 계산의 전제입니다.
- 발화 순서는 무작위로 섞여 있으며 대화 맥락은 제공되지 않습니다. 시스템이 실제로
  단일 발화만 보고 판정하기 때문이며, 맥락이 있었다면 달랐겠다고 판단되는 경우에는
  메모란에 적어 주십시오.
"""


def load_frozen() -> list[dict]:
    if not FROZEN.exists():
        sys.exit(f"동결된 대상 집합이 없다. 먼저 freeze를 실행하라: {FROZEN}")
    return list(csv.DictReader(FROZEN.open(encoding="utf-8-sig")))


def cmd_freeze(args) -> None:
    from eval_real_logs import load_logs
    rows = load_logs()
    excl = [e for e in (args.exclude or [])]

    def drop(nick: str) -> bool:
        return any(e in (nick or "") for e in excl)

    # load_logs는 별명을 돌려주지 않으므로 여기서 직접 다시 읽는다
    import pathlib

    import psycopg2
    url = [l.split("=", 1)[1].strip()
           for l in (ROOT / ".env.local").read_text(encoding="utf-8").splitlines()
           if l.startswith("DATABASE_URL=")][0]
    conn = psycopg2.connect(url); cur = conn.cursor()
    cur.execute("""
        SELECT id, nickname, user_message, intent, risk_level,
               (created_at at time zone 'Asia/Seoul')::date
          FROM conversation_logs
         WHERE user_message IS NOT NULL AND length(trim(user_message)) > 0
           AND (created_at at time zone 'Asia/Seoul') < %s::date + 1
         ORDER BY id
    """, (args.until,))
    keep = [{"id": r[0], "nickname": r[1], "발화": r[2].strip(),
             "시스템_의도": r[3], "시스템_위험도": r[4], "날짜": r[5].isoformat()}
            for r in cur.fetchall() if not drop(r[1])]
    cur.close(); conn.close()

    FROZEN.parent.mkdir(parents=True, exist_ok=True)
    with FROZEN.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(keep[0]))
        w.writeheader(); w.writerows(keep)
    # 원문이 든 위 파일은 저장소에 올리지 않는다. 대신 어느 행을 썼는지만 적은
    # 명세를 따로 남겨 두어야 표본의 정의가 재현 가능해진다. 실제로 이 연구는
    # 로그를 매번 라이브로 조회하였고, 그 탓에 보고한 건수가 뒤에 재현되지 않았다.
    ids = [str(x["id"]) for x in keep]
    digest = hashlib.sha256(",".join(ids).encode()).hexdigest()[:16]
    MANIFEST.write_text(
        f"# 운영 로그 표본 정의 — 원문은 포함하지 않는다\n"
        f"# 기준일: {args.until} 까지 · 제외: {excl or '없음'}\n"
        f"# 건수: {len(ids)} · sha256(앞 16자리): {digest}\n"
        + "\n".join(ids) + "\n", encoding="utf-8")

    speakers = len({x["nickname"] for x in keep})
    print(f"동결: {len(keep)}건 · 화자 {speakers}명 → {FROZEN}")
    print(f"명세: {MANIFEST} (sha256 {digest})")
    print(f"  제외 문자열: {excl or '없음'} · 기준일: {args.until} 까지")
    print(f"  참고: 로그 원본 {len(rows)}건")


def cmd_export(args) -> None:
    rows = load_frozen()
    order = list(range(len(rows)))
    random.Random(20260808).shuffle(order)        # 시스템 판정 순서가 단서가 되지 않게
    ANNO_DIR.mkdir(parents=True, exist_ok=True)
    guide = write_guide(ANNO_DIR / "주석_지침", GUIDE)
    for a in range(1, args.annotators + 1):
        p = write_sheet(ANNO_DIR / f"annotator{a}",
                        ["id", "발화", "라벨", "메모"],
                        [[rows[i]["id"], rows[i]["발화"], "", ""] for i in order],
                        choices={"라벨": LABELS},
                        widths={"id": 8, "발화": 70, "라벨": 12, "메모": 40})
        print(f"생성: {p} ({len(rows)}건)")
    print(f"지침: {guide}")
    print(f"라벨은 {LABELS} 중 하나를 드롭다운에서 고른다.")


def kappa(a: list[str], b: list[str], weighted: bool) -> float:
    """코헨의 카파. weighted면 라벨을 순서형으로 보고 선형 가중을 쓴다."""
    idx = {l: i for i, l in enumerate(LABELS)}
    n = len(a)
    k = len(LABELS)

    def w(i, j):
        return 1.0 if i == j else (1 - abs(i - j) / (k - 1) if weighted else 0.0)

    obs = sum(w(idx[x], idx[y]) for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    exp = sum(w(idx[la], idx[lb]) * ca[la] * cb[lb] for la in LABELS for lb in LABELS)
    exp /= n * n
    return (obs - exp) / (1 - exp) if exp < 1 else float("nan")


def cmd_kappa(args) -> None:
    files = sorted(ANNO_DIR.glob("annotator*.xlsx"))
    sheets = []
    for p in files:
        if p.name.startswith("~$"):              # 엑셀이 열어 둔 동안 만드는 잠금 파일
            continue
        d = {r["id"]: r.get("라벨", "") for r in read_sheet(p)}
        if not any(d.values()):
            print(f"⚠ 비어 있음, 건너뜀: {p.name}")
            continue
        sheets.append((p.name, d))
    if len(sheets) < 2:
        sys.exit("주석이 채워진 시트가 둘 미만이다.")

    (n1, d1), (n2, d2) = sheets[0], sheets[1]
    ids = [i for i in d1 if d1.get(i) and d2.get(i)]
    a = [d1[i] for i in ids]; b = [d2[i] for i in ids]
    bad = {x for x in a + b} - set(LABELS)
    if bad:
        sys.exit(f"알 수 없는 라벨: {bad}. 허용: {LABELS}")

    print(f"{n1} vs {n2} — 공통 주석 {len(ids)}건")
    print(f"  단순 일치율   {sum(x == y for x, y in zip(a, b)) / len(a):.1%}")
    print(f"  코헨 κ        {kappa(a, b, False):.3f}")
    print(f"  선형 가중 κ   {kappa(a, b, True):.3f}")
    print(f"  {n1} 분포: {dict(Counter(a))}")
    print(f"  {n2} 분포: {dict(Counter(b))}")
    dis = [(i, d1[i], d2[i]) for i in ids if d1[i] != d2[i]]
    print(f"  불일치 {len(dis)}건" + (" — 합의 회의 대상" if dis else ""))


def _selfcheck() -> None:
    a = ["응급", "비응급", "확인필요", "응급"]
    assert abs(kappa(a, a, False) - 1.0) < 1e-9          # 완전 일치
    assert abs(kappa(a, a, True) - 1.0) < 1e-9
    x = ["응급"] * 4 + ["비응급"] * 4
    y = ["비응급"] * 4 + ["응급"] * 4                     # 완전 반대, 주변분포 동일
    assert kappa(x, y, False) < 0
    # 가중 κ는 인접 라벨의 불일치를 덜 벌한다
    p = ["응급", "응급", "비응급", "비응급"]
    q = ["확인필요", "응급", "비응급", "비응급"]
    assert kappa(p, q, True) > kappa(p, q, False)
    print("자기 점검 통과")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze"); f.set_defaults(fn=cmd_freeze)
    f.add_argument("--until", default="2026-08-02")
    f.add_argument("--exclude", nargs="*", default=[],
                   help="별명에 이 문자열이 들어가면 제외한다 (연구진·부하시험 계정)")
    e = sub.add_parser("export"); e.set_defaults(fn=cmd_export)
    e.add_argument("--annotators", type=int, default=2)
    k = sub.add_parser("kappa"); k.set_defaults(fn=cmd_kappa)
    sub.add_parser("selfcheck").set_defaults(fn=lambda a: _selfcheck())
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
