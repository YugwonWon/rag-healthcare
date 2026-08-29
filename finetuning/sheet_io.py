"""사람이 열어볼 파일을 만든다 — 인코딩 협상이 필요 없는 형식으로.

왜 필요한가: 주석 시트와 지침을 CSV·마크다운으로 내보냈더니 받는 쪽에서 한글이
깨졌다. CSV는 BOM을 붙여도 Excel(특히 macOS판)이 UTF-8로 열어 준다는 보장이 없고,
.md는 Windows에서 확장자가 낯설어 메모장이 CP949로 읽는다. 인코딩을 더 만지는
대신 형식을 바꾼다. xlsx는 내부가 UTF-8로 고정된 zip이라 협상 자체가 없고,
.txt는 BOM을 붙이면 메모장이 UTF-8로 인식한다.

기계가 읽는 파일(동결된 표본 등)은 그대로 CSV를 쓴다. 여기 있는 것은 사람에게
건네는 파일 전용이다.
"""
from __future__ import annotations

import re
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation


def write_guide(path: Path, markdown: str) -> Path:
    """지침을 메모장에서 바로 읽히는 .txt로 쓴다. 마크다운 기호는 걷어낸다."""
    t = re.sub(r"^#{1,6}\s*", "", markdown, flags=re.M)
    t = re.sub(r"\*\*(.+?)\*\*", r"\1", t)
    t = re.sub(r"^- ", "· ", t, flags=re.M)
    path = path.with_suffix(".txt")
    # BOM이 없으면 Windows 메모장이 CP949로 읽어 전부 깨진다. 줄바꿈도 CRLF로.
    path.write_bytes(b"\xef\xbb\xbf" + t.replace("\n", "\r\n").encode("utf-8"))
    return path


def write_sheet(path: Path, header: list[str], rows: list[list],
                *, choices: dict[str, list[str]] | None = None,
                widths: dict[str, int] | None = None) -> Path:
    """주석 시트를 xlsx로 쓴다. choices를 주면 해당 열에 드롭다운을 건다."""
    path = path.with_suffix(".xlsx")
    wb = Workbook()
    ws = wb.active
    ws.append(header)
    for r in rows:
        ws.append(list(r))
    ws.freeze_panes = "A2"                       # 스크롤해도 머리글이 남는다
    for i, name in enumerate(header, start=1):
        ws.column_dimensions[get_column_letter(i)].width = (widths or {}).get(name, 14)

    # 라벨을 손으로 적게 두면 오타·표기 흔들림이 반드시 생기고, 그러면 일치도
    # 계산이 알 수 없는 라벨에서 멈춘다. 목록에서 고르게 한다.
    for name, opts in (choices or {}).items():
        col = get_column_letter(header.index(name) + 1)
        dv = DataValidation(type="list", formula1='"' + ",".join(opts) + '"',
                            allow_blank=True, showDropDown=False)
        dv.error = "목록에 있는 값 중 하나를 고르십시오."
        ws.add_data_validation(dv)
        dv.add(f"{col}2:{col}{len(rows) + 1}")

    wb.save(path)
    return path


def read_sheet(path: Path) -> list[dict]:
    """작성된 xlsx를 되읽는다. 빈 셀은 빈 문자열로 맞춘다."""
    ws = load_workbook(path.with_suffix(".xlsx"), data_only=True).active
    it = ws.iter_rows(values_only=True)
    header = [str(c).strip() if c is not None else "" for c in next(it)]
    out = []
    for row in it:
        if all(c is None or str(c).strip() == "" for c in row):
            continue
        out.append({h: ("" if v is None else str(v).strip())
                    for h, v in zip(header, row)})
    return out


def _selfcheck() -> None:
    import tempfile
    d = Path(tempfile.mkdtemp())
    g = write_guide(d / "지침.md", "# 제목\n\n- **굵게** 항목\n")
    assert g.suffix == ".txt"
    raw = g.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "BOM이 없으면 메모장에서 깨진다"
    txt = raw.decode("utf-8-sig")
    assert "제목" in txt and "#" not in txt and "**" not in txt
    assert "· 굵게 항목" in txt.replace("\r\n", "\n")

    p = write_sheet(d / "s.csv", ["id", "발화", "라벨"],
                    [[1, "머리가 아파", ""], [2, "배고파", ""]],
                    choices={"라벨": ["응급", "비응급"]})
    assert p.suffix == ".xlsx"
    back = read_sheet(p)
    assert len(back) == 2 and back[0]["발화"] == "머리가 아파"
    assert back[0]["라벨"] == "", "빈 셀은 빈 문자열이어야 한다"
    print("자기 점검 통과")


if __name__ == "__main__":
    _selfcheck()
