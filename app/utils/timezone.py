"""
시간대 유틸리티
한국 시간(KST) 처리를 위한 헬퍼 함수들
"""

from datetime import datetime, timezone, timedelta

# 한국 시간대 (KST = UTC+9)
KST = timezone(timedelta(hours=9))


def get_kst_now() -> datetime:
    """현재 한국 시간 반환"""
    return datetime.now(KST)


def get_kst_hour() -> int:
    """현재 한국 시간의 시(hour) 반환"""
    return get_kst_now().hour


def get_kst_date_str() -> str:
    """현재 한국 날짜 문자열 반환 (YYYY-MM-DD)"""
    return get_kst_now().strftime("%Y-%m-%d")


def get_kst_season() -> str:
    """현재 한국의 계절 반환 (봄/여름/가을/겨울).

    소형(2.1B) 모델은 '7월'만 보고 여름임을 추론하지 못해 파인튜닝 데이터의
    계절 인사("날씨가 추워졌네요")를 그대로 재생하는 문제가 있다 — 프롬프트에
    계절을 명시적으로 넣어주기 위한 헬퍼."""
    month = get_kst_now().month
    if month in (3, 4, 5):
        return "봄"
    if month in (6, 7, 8):
        return "여름"
    if month in (9, 10, 11):
        return "가을"
    return "겨울"


def get_kst_datetime_str() -> str:
    """현재 한국 날짜시간 문자열 반환 (LLM이 이해하기 쉬운 형식)"""
    now = get_kst_now()
    hour = now.hour
    minute = now.minute
    
    # 오전/오후 구분
    if hour < 12:
        period = "오전"
        display_hour = hour if hour > 0 else 12
    else:
        period = "오후"
        display_hour = hour - 12 if hour > 12 else 12
    
    # 예: "2026년 1월 10일 오후 3시 25분"
    return now.strftime(f"%Y년 %m월 %d일 {period} {display_hour}시 {minute:02d}분")


def format_kst_time(dt: datetime) -> str:
    """datetime을 한국 시간 문자열로 변환"""
    if dt.tzinfo is None:
        # naive datetime이면 KST로 간주
        dt = dt.replace(tzinfo=KST)
    return dt.astimezone(KST).strftime("%H:%M")
