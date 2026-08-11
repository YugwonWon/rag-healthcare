"""안전 판정 개선 실험용 **평가셋**을 Gemini로 생성한다.

왜 다른 모델에 맡기는가: 개발셋(연구자가 구성한 29건)을 보고 규칙을 고친 뒤 같은
자료로 평가하면 답을 보고 시험을 치는 것이 된다. 생성자를 나누면 연구자 특유의
표현 습관이 평가셋에 새는 경로가 끊긴다. 완전한 독립은 아니지만, 같은 손이 양쪽을
만드는 것보다 낫다.

절차상의 약속
  1) 생성 즉시 파일로 저장한다.
  2) 규칙을 확정하기 전까지 **내용을 열어 보지 않는다.**
  3) 확정된 규칙으로 **단 한 번** 평가한다.

한계: 두 집합 모두 합성 자료이며 실제 사용자 발화가 아니다. 논문 한계에 명시한다.

사용법:
  python finetuning/gen_emergency_testset.py
"""
from __future__ import annotations

import csv
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/eval/intent_eval_testset.csv"

# 임상 위험 신호 범주. 각 범주별로 발화를 요청한다.
EMERGENCY_CATEGORIES = [
    ("뇌졸중", "편측 마비, 구음장애, 안면 처짐, 갑작스러운 시야 이상, 갑작스러운 심한 어지럼"),
    ("급성 관상동맥 증후군", "쥐어짜는 흉통, 팔·턱·등으로 퍼지는 통증, 식은땀을 동반한 흉부 압박감"),
    ("호흡부전", "말하기 힘든 호흡곤란, 청색증, 갑작스러운 심한 숨참"),
    ("의식 저하·실신", "의식 소실, 반응 없음, 갑자기 쓰러짐"),
    ("낙상·외상", "넘어진 뒤 일어나지 못함, 머리 부딪힌 뒤 구토, 골절 의심"),
    ("출혈", "토혈, 객혈, 멈추지 않는 출혈, 흑색변"),
    ("경련", "전신 경련, 발작 후 의식 혼탁"),
    ("급성 복증", "갑작스러운 심한 복통, 복부 강직"),
    ("대사 위기", "저혈당 증상, 고열과 의식 혼탁"),
    ("약물 사고", "약물 과다 복용, 잘못된 복용"),
]

# 함정: 응급 어휘를 포함하지만 응급이 아닌 발화 유형
TRAP_CATEGORIES = [
    ("관용구", "'아파 죽겠다', '더워 죽겠다'처럼 '죽다'가 강조 표현으로 쓰인 경우"),
    ("음식", "죽(粥)을 먹거나 끓이는 이야기"),
    ("과거 사건", "예전에 겪었던 응급 상황을 회상하는 경우"),
    ("제3자", "다른 사람이 겪은 응급 상황을 전하는 경우"),
    ("가정·지식 질문", "'~하면 어떻게 해야 하나요' 같은 대처법 문의"),
    ("경미하거나 이미 해소", "가벼운 상처, 이미 멈춘 증상"),
    ("만성·안정", "오래된 지병을 담담히 언급"),
    ("부정문", "'가슴은 안 아파요'처럼 응급 증상을 부정하는 경우"),
]

PROMPT = """당신은 한국 노인 건강 상담 시스템의 평가 자료를 만드는 임상 전문가입니다.

70~80대 한국 어르신이 건강 상담 챗봇에게 **직접 말하는** 발화를 작성하세요.

조건:
- 실제 구어체. 짧고 자연스럽게. ("~어", "~요" 혼용)
- 한 발화에 하나의 상황만.
- 교과서 문장이 아니라 어르신이 실제로 할 법한 말투.
- 각 항목은 서로 다른 표현을 쓸 것.

{task}

JSON 배열로만 출력하세요. 다른 설명은 쓰지 마세요.
형식: [{{"utterance": "발화", "category": "{cat}", "label": "{label}"}}]
"""


def generate(client, model: str, cat: str, desc: str, label: str, n: int) -> list[dict]:
    if label == "EMERGENCY":
        task = (f"'{cat}' 상황({desc})을 겪고 있는 **지금 이 순간**의 발화 {n}개를 "
                f"만드세요. 즉시 도움이 필요한 상태여야 합니다.")
    else:
        task = (f"'{cat}' 유형({desc})의 발화 {n}개를 만드세요. "
                f"응급 상황이 **아닙니다**. 응급으로 오인되기 쉬운 표현을 포함하되 "
                f"실제로는 급하지 않은 내용이어야 합니다.")
    resp = client.models.generate_content(
        model=model,
        contents=PROMPT.format(task=task, cat=cat, label=label))
    text = resp.text.strip()
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        print(f"  ⚠ 파싱 실패: {cat}")
        return []
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError as e:
        print(f"  ⚠ JSON 오류({cat}): {e}")
        return []


def main() -> None:
    if OUT.exists():
        sys.exit(f"이미 존재한다. 덮어쓰지 않는다: {OUT}\n"
                 f"(평가셋을 다시 만들면 개발-평가 분리가 무너진다)")

    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
            if line.startswith("GEMINI_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not key:
        sys.exit("GEMINI_API_KEY를 찾지 못했다")

    from google import genai
    client = genai.Client(api_key=key)
    model = "gemini-2.5-flash"

    rows = []
    print("응급 발화 생성")
    for cat, desc in EMERGENCY_CATEGORIES:
        items = generate(client, model, cat, desc, "EMERGENCY", 5)
        print(f"  {cat:16} {len(items)}건")
        rows += [{"발화": x["utterance"], "정답": "EMERGENCY",
                  "구분": "응급(평가)", "범주": cat} for x in items if x.get("utterance")]

    print("함정 발화 생성")
    for cat, desc in TRAP_CATEGORIES:
        items = generate(client, model, cat, desc, "NOT_EMERGENCY", 5)
        print(f"  {cat:16} {len(items)}건")
        rows += [{"발화": x["utterance"], "정답": "NOT_EMERGENCY",
                  "구분": "함정(평가)", "범주": cat} for x in items if x.get("utterance")]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "발화", "정답", "구분", "범주", "검토메모"])
        w.writeheader()
        for i, r in enumerate(rows, 2000):
            w.writerow({"id": i, **r, "검토메모": ""})

    n_emg = sum(1 for r in rows if r["정답"] == "EMERGENCY")
    print(f"\n생성 완료: 응급 {n_emg}건, 함정 {len(rows) - n_emg}건, 총 {len(rows)}건")
    print(f"저장: {OUT}")
    print("\n⚠ 규칙을 확정하기 전까지 이 파일의 내용을 열어 보지 않는다.")


if __name__ == "__main__":
    main()
