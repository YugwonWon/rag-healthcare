"""
의도 분류용 프로토타입(예시 문장) 임베딩

키워드 목록을 계속 늘리는 방식의 한계를 대체한다. 키워드는 표현을 하나하나
등록해야 해서("어지러"는 있는데 "핑 돌"은 없어 잡담으로 새는 식) 관리 부담이
계속 늘어나는 반면, 예시 문장을 임베딩해 두고 의미 유사도로 판단하면 등록하지
않은 표현도 같은 뜻이면 잡힌다.

문서(healthcare_docs) 기반 승격과 다른 점: 문서 기반은 해당 주제의 문서가
있어야만 구제가 되므로 두통·치통처럼 문서가 없는 주제는 잡지 못한다. 예시
문장은 코퍼스 보유 여부와 무관하게 동작한다.

비용: 질문당 임베딩 1회(실측 ~20ms) + 프로토타입 수십 개와의 내적(수 μs).
LLM 분류(300~500ms)보다 한 자릿수 이상 싸서 음성 대화에도 무리가 없다.

안전 관련 의도(BLOCKED/EMERGENCY/END_CONVERSATION)는 여기서 다루지 않는다 —
확률적 판단에 맡기면 안 되므로 키워드·정규식으로 결정론적으로 남긴다.
"""

from typing import Optional, Tuple

import numpy as np

from app.graph import Intent
from app.config import settings
from app.logger import get_logger

logger = get_logger(__name__)


# 의도별 예시 문장. 새 표현이 안 잡히면 키워드가 아니라 여기에 문장을 추가한다.
# 어르신의 실제 말투(짧고 구어체)를 반영해야 짧은 입력에서도 유사도가 산다.
INTENT_PROTOTYPES: dict[Intent, list[str]] = {
    Intent.HEALTH_CONSULT: [
        "머리가 아파요",
        "배가 아파서 불편해요",
        "어지러워요",
        "일어설 때 머리가 핑 돌아요",
        "손이 떨려요",
        "발이 자꾸 부어요",
        "귀에서 소리가 나요",
        "잠을 잘 못 자요",
        "숨이 차고 기운이 없어요",
        "무릎이 쑤시고 걷기 힘들어요",
        "변이 잘 안 나와요",
        "눈이 침침하고 잘 안 보여요",
        "피부가 가렵고 트러블이 생겼어요",
        "소변을 자주 보고 참기 어려워요",
        "기억이 자꾸 깜빡깜빡해요",
    ],
    Intent.MEDICATION: [
        "약을 먹어야 하나요",
        "혈압약을 먹고 있는데 괜찮을까요",
        "약 먹는 시간을 놓쳤어요",
        "약을 끊어도 되나요",
        "약을 먹으면 속이 불편해요",
        "약이 너무 많아서 걱정이에요",
        "새로 처방받은 약이 있어요",
    ],
    Intent.LIFESTYLE: [
        "운동을 어떻게 하면 좋을까요",
        "밥을 어떻게 챙겨 먹어야 할까요",
        "산책을 자주 하는 게 좋을까요",
        "물을 얼마나 마셔야 하나요",
        "건강하게 지내려면 무엇을 해야 하나요",
        "생활 습관을 고치고 싶어요",
    ],
    Intent.GENERAL_CHAT: [
        "안녕하세요",
        "오늘 날씨가 참 좋네요",
        "손주가 놀러 왔어요",
        "심심해요",
        "옛날 이야기를 하고 싶어요",
        "노래 부르는 걸 좋아해요",
        "고마워요",
        "밥 먹었어요?",
        "오늘 기분이 좋아요",
        "친구를 만나고 왔어요",
    ],
}

# 지연 초기화 캐시: (의도 배열, 정규화된 임베딩 행렬)
_intents: Optional[list[Intent]] = None
_matrix: Optional[np.ndarray] = None


def _normalize(v: np.ndarray) -> np.ndarray:
    """행 단위 L2 정규화 — 정규화해 두면 코사인 유사도가 내적 한 번으로 끝난다."""
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.clip(norm, 1e-12, None)


def build_prototypes(force: bool = False) -> bool:
    """프로토타입 임베딩을 계산해 캐시한다. 성공 여부를 반환한다.

    앱 시작 시 워밍업에서 한 번 불러 두면 첫 대화가 느려지지 않는다.
    """
    global _intents, _matrix
    if _matrix is not None and not force:
        return True

    try:
        from app.langchain_store import get_langchain_store

        texts: list[str] = []
        intents: list[Intent] = []
        for intent, examples in INTENT_PROTOTYPES.items():
            for ex in examples:
                texts.append(ex)
                intents.append(intent)

        embeddings = get_langchain_store().embeddings.embed_documents(texts)
        _matrix = _normalize(np.asarray(embeddings, dtype=np.float32))
        _intents = intents
        logger.info(f"🧭 의도 프로토타입 {len(texts)}개 임베딩 완료")
        return True
    except Exception as e:
        logger.warning(f"의도 프로토타입 임베딩 실패(키워드 분류로 동작): {e}")
        _intents, _matrix = None, None
        return False


def classify_by_prototype(message: str) -> Tuple[Optional[Intent], float]:
    """예시 문장과의 의미 유사도로 의도를 추정한다.

    Returns:
        (Intent, similarity). 판단이 서지 않으면 (None, 유사도).
        - 최고 유사도가 INTENT_PROTOTYPE_MIN_SIM 미만이면 판단 보류
        - 1·2위 의도의 유사도 차가 INTENT_PROTOTYPE_MARGIN 미만이면 보류
          (경계에 걸친 문장을 억지로 한쪽으로 밀지 않는다)
    """
    if _matrix is None and not build_prototypes():
        return None, 0.0

    try:
        from app.langchain_store import get_langchain_store

        q = np.asarray(
            get_langchain_store().embeddings.embed_query(message), dtype=np.float32
        )
        sims = _matrix @ _normalize(q)
    except Exception as e:
        logger.debug(f"프로토타입 분류 스킵: {e}")
        return None, 0.0

    # 의도별 최고 유사도
    best: dict[Intent, float] = {}
    for intent, sim in zip(_intents, sims):
        s = float(sim)
        if s > best.get(intent, -1.0):
            best[intent] = s

    ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
    top_intent, top_sim = ranked[0]

    if top_sim < settings.INTENT_PROTOTYPE_MIN_SIM:
        return None, top_sim
    if len(ranked) > 1 and (top_sim - ranked[1][1]) < settings.INTENT_PROTOTYPE_MARGIN:
        return None, top_sim

    return top_intent, top_sim
