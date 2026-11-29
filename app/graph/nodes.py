"""
LangGraph 노드 함수들
각 노드는 ConversationState를 받아 변경할 필드만 dict로 반환한다.
"""

import re

from app.graph import ConversationState, Intent
from app.graph.intent_classifier import classify_intent
from app.graph.intent_prototypes import classify_by_prototype
from app.graph.query_rewriter import extract_topic
from app.config import settings, prompts
from app.model import get_llm
from app.langchain_store import get_langchain_store
from app.preprocessing import HealthSignalDetector
from app.utils import get_kst_now, get_kst_datetime_str, get_kst_season
from app.logger import get_logger

logger = get_logger(__name__)

# 전처리 모듈 (지연 초기화)
_health_detector: HealthSignalDetector | None = None

# 프로토타입 임베딩으로 덮어쓰지 않는 안전·구조 의도.
# 응급·차단·대화종료는 확률적 유사도가 아니라 규칙으로 결정론적으로 판단해야 한다.
_SAFETY_INTENTS = (Intent.BLOCKED, Intent.EMERGENCY, Intent.END_CONVERSATION)


def _get_health_detector() -> HealthSignalDetector:
    global _health_detector
    if _health_detector is None:
        _health_detector = HealthSignalDetector()
    return _health_detector


def _has_health_signal(message: str) -> bool:
    """빠른 키워드 사전 필터: 건강 관련 키워드가 있으면 True → 형태소 분석 실행."""
    return any(kw in message for kw in _HEALTH_TOPIC_KEYWORDS)


def _default_health_analysis(message: str) -> dict:
    """형태소 분석 스킵 시 기본 건강 분석 결과."""
    return {
        "overall_risk": "low",
        "detected_health_terms": [],
        "risk_categories": [],
        "summary": "",
        "enhanced_query": message,
    }


# ============================================================
# 노드 1: 전처리 — NER + 건강 분석 + 대화 이력 로딩
# ============================================================

async def preprocess_node(state: ConversationState) -> dict:
    """전처리: 건강 분석, 대화 이력 로딩, 반복 질문·주제 이탈 감지"""
    nickname = state["nickname"]
    message = state["message"]

    logger.info(f"📥 preprocess | nickname={nickname} | msg={message[:40]}...")

    # 현재 시간 — 계절을 명시해 소형 모델이 "7월=여름"을 추론 못 해서
    # 겨울 인사("날씨가 추워졌네요")를 내뱉는 문제를 막는다.
    current_time = f"{get_kst_datetime_str()} (지금은 {get_kst_season()}입니다)"

    # 형태소 분석 + N-gram 건강 분석 (건강 키워드가 없으면 스킵하여 속도 개선)
    if _has_health_signal(message):
        detector = _get_health_detector()
        try:
            health_analysis = detector.get_risk_summary(message)
        except Exception as e:
            logger.warning(f"건강 분석 오류 (기본값): {e}")
            health_analysis = _default_health_analysis(message)
    else:
        logger.debug(f"건강 키워드 없음 → 분석 스킵 | msg={message[:30]}")
        health_analysis = _default_health_analysis(message)

    # 환자 프로필 조회
    store = get_langchain_store()
    patient_profile = await store.get_profile(nickname)

    # 대화 이력 로딩 (시간순, 최근 N개)
    conversation_history = await _load_conversation_history(nickname)

    # 직전 대화에서 주제 추출 + 이전 주제 목록
    recent_topic = ""
    previous_topics: list[str] = []
    turn_count = len([h for h in conversation_history if h.get("role") == "user"])
    for entry in reversed(conversation_history):
        if entry.get("role") == "user":
            topic = extract_topic(entry["content"])
            if not recent_topic:
                recent_topic = topic
            if topic and topic not in previous_topics:
                previous_topics.append(topic)

    # ── 같은 주제 후속 세부 질문 감지 ──
    # 반복 질문 감지보다 먼저 본다. "욕창의 원인과 원리" → "욕창의 원인"은 겹침 비율이
    # 1.0이라 반복 질문으로도 잡히는데, 그쪽 지침("처음 듣는 것처럼")은 초점 이동을
    # 지시하지 않아 직전 답변을 그대로 다시 쓰게 된다. 표현이 달라졌다면 되묻는 게
    # 아니라 초점을 좁힌 것으로 보고 이쪽을 우선한다.
    same_topic_followup = _detect_same_topic_followup(message, conversation_history)

    # ── 반복 질문 감지 (글자까지 똑같이 되묻는 치매 어르신의 진짜 반복) ──
    repeated_question = (
        False if same_topic_followup
        else _detect_repeated_question(message, conversation_history)
    )

    # ── 주제 이탈 감지 ──
    topic_drifted = _detect_topic_drift(message, recent_topic, conversation_history)

    return {
        "current_time": current_time,
        "health_analysis": health_analysis,
        "enhanced_query": health_analysis.get("enhanced_query", message),
        "risk_level": health_analysis.get("overall_risk", "low"),
        "detected_symptoms": health_analysis.get("detected_health_terms", []),
        "patient_profile": patient_profile,
        "conversation_history": conversation_history,
        "recent_topic": recent_topic,
        "turn_count": turn_count,
        "previous_topics": previous_topics,
        "repeated_question": repeated_question,
        "same_topic_followup": same_topic_followup,
        "topic_drifted": topic_drifted,
    }


async def _load_conversation_history(nickname: str) -> list[dict]:
    """대화 이력을 시간순으로 로딩한다 (최근 3턴 = 6메시지)."""
    store = get_langchain_store()
    return store.get_recent_conversations(nickname, limit=3)


# ============================================================
# 노드 2: 의도 분류
# ============================================================

def classify_intent_node(state: ConversationState) -> dict:
    """키워드 기반 의도 분류"""
    message = state["message"]
    recent_topic = state.get("recent_topic", "")
    turn_count = state.get("turn_count", 0)

    intent, confidence = classify_intent(
        message,
        recent_topic=recent_topic,
        turn_count=turn_count,
    )

    # ── 프로토타입(예시 문장) 임베딩 분류 ──
    # 주제 의도(건강상담·복약·생활습관·잡담)는 키워드 목록 대신 의미 유사도로
    # 정한다. 키워드는 표현을 하나하나 등록해야 해서 "어지러"는 있는데 "핑 돌"은
    # 없어 잡담으로 새는 식의 구멍이 계속 생긴다.
    #
    # 건드리지 않는 것:
    #  - 안전 의도(BLOCKED/EMERGENCY/END_CONVERSATION): 확률적 판단에 맡기지 않는다.
    #  - 명시적 후속질문(FOLLOWUP 0.85, "그럼 어떻게 해?"): 대화 구조라 임베딩과
    #    성격이 다르다. 길이 기반 FOLLOWUP(0.75/0.6)만 재판단 대상.
    if settings.INTENT_PROTOTYPE_ENABLED and intent not in _SAFETY_INTENTS:
        if not (intent == Intent.FOLLOWUP and confidence >= 0.85):
            proto_intent, sim = classify_by_prototype(message)
            if proto_intent is not None and proto_intent != intent:
                logger.info(
                    f"🧭 프로토타입 분류: {intent.value} → {proto_intent.value} (sim={sim:.3f})"
                )
                intent, confidence = proto_intent, min(0.9, sim + 0.2)

    # ── RAG 안전망: 키워드 분류가 GENERAL_CHAT으로 떨어졌더라도, KURE 검색이
    # 전문문서를 강하게 매칭하면(dist < 임계값) HEALTH_CONSULT로 승격한다.
    # 키워드 목록에 없는 표현("난청/보청기" 등)이 잡담으로 새어 RAG를 통째로
    # 건너뛰고 엉뚱한 답을 하던 문제를 임베딩 유사도로 구제한다.
    #
    # 길이 기반 FOLLOWUP(신뢰도 0.75/0.6)도 구제 대상에 포함한다. 어르신은 원래
    # 짧게 말씀하셔서("손이 떨려", "발이 자꾸 부어") 대화가 시작된 뒤에는 건강
    # 호소가 "10자 이하 → 후속질문" 규칙에 걸려버린다. 실측(2026-07) 같은 문장이
    # 첫 메시지면 health_consult, 대화 중이면 followup으로 갈렸다. FOLLOWUP은
    # 검색은 하지만 프롬프트가 "2~3문장으로 짧게"뿐이라 구체적 대처법 지시가
    # 빠져 답변이 부실해진다. 명시적 후속 패턴(0.85, "그럼 어떻게 해?")은 진짜
    # 후속질문이므로 구제 대상에서 제외한다.
    rescue_target = intent == Intent.GENERAL_CHAT or (
        intent == Intent.FOLLOWUP and confidence <= 0.75
    )
    if rescue_target:
        try:
            store = get_langchain_store()
            hits = store.search_documents(message, k=3)
            hc = [h for h in hits if h.get("metadata", {}).get("category") == "healthcare_docs"]
            if hc and hc[0].get("score", 9.9) < settings.INTENT_RAG_RESCUE_DISTANCE:
                logger.info(
                    f"🔁 RAG 승격: {intent.value} → health_consult "
                    f"(dist={hc[0]['score']:.3f}, doc={hc[0]['metadata'].get('source_name')})"
                )
                intent, confidence = Intent.HEALTH_CONSULT, 0.7
        except Exception as e:
            logger.debug(f"RAG 안전망 스킵: {e}")

    logger.info(f"🏷️ intent={intent.value} | confidence={confidence:.2f} | msg={message[:30]}")

    # 응급 키워드 별도 추출
    from app.graph.intent_classifier import EMERGENCY_KEYWORDS
    emergency_hits = [kw for kw in EMERGENCY_KEYWORDS if kw in message]

    return {
        "intent": intent,
        "intent_confidence": confidence,
        "emergency_keywords": emergency_hits,
    }


# ============================================================
# 노드 3: 문서 검색 (RAG + GraphRAG)
# ============================================================

def retrieve_node(state: ConversationState) -> dict:
    """벡터 검색 + 지식그래프 검색 (원본 메시지 + 건강 키워드로 검색)"""
    # 건강 키워드 확장 쿼리 또는 원본 메시지 사용 (쿼리 재작성 없음)
    query = state.get("enhanced_query") or state["message"]
    intent = state.get("intent", Intent.GENERAL_CHAT)

    # 일반 대화면 문서 검색 생략
    if intent == Intent.GENERAL_CHAT:
        return {
            "retrieved_docs": [],
            "graph_context": "",
        }

    # 벡터 검색
    # 대화예제(conversations)보다 전문 문서(healthcare_docs)를 우선 참고한다.
    # 상위 k개만 뽑아 거르면 대화예제가 상위를 차지할 때 전문 문서가 몇 개 안 남으므로,
    # 넉넉히(k*4) 검색한 뒤 healthcare_docs만 골라 상위 RAG_TOP_K개를 채운다.
    # 거리(score, 낮을수록 유사)가 RAG_MAX_DISTANCE를 넘는 문서는 버린다 —
    # 코퍼스에 없는 주제일 때 무관 문서가 주입돼 답변이 산으로 가는 것 방지.
    store = get_langchain_store()
    doc_results = store.search_documents(query, k=settings.RAG_TOP_K * 4)
    retrieved_docs = [
        d.get("content", "")[:300] for d in doc_results
        if d.get("metadata", {}).get("category") == "healthcare_docs"
        and d.get("score", 9.9) < settings.RAG_MAX_DISTANCE
    ][:settings.RAG_TOP_K]

    # GraphRAG 지식그래프 검색 (Neo4j)
    # 설정을 실제로 읽는다. 예전에는 GRAPHRAG_ENABLED가 정의만 되어 있고 아무도
    # 보지 않아, 꺼도 Neo4j에 붙어 매 검색마다 질의가 나갔다.
    graph_context = ""
    if settings.GRAPHRAG_ENABLED:
        try:
            from app.knowledge_graph import get_graph_rag
            graph_rag = get_graph_rag()
            if state.get("is_voice", True):
                graph_context = graph_rag.search(query, max_parts=settings.VOICE_GRAPH_PARTS)
            else:
                graph_context = graph_rag.search(query)
        except Exception as e:
            logger.debug(f"GraphRAG 검색 스킵: {e}")

    logger.info(f"🔍 검색 완료 | docs={len(retrieved_docs)} | graph={'있음' if graph_context else '없음'}")

    return {
        "retrieved_docs": retrieved_docs,
        "graph_context": graph_context,
    }


# ============================================================
# 노드 5-A: 응급 상황 처리
# ============================================================

def emergency_node(state: ConversationState) -> dict:
    """응급 상황 알림 생성"""
    nickname = state["nickname"]
    message = state["message"]
    keywords = state.get("emergency_keywords", [])
    profile = state.get("patient_profile", {})

    emergency_contact = profile.get("emergency_contact", "")

    alert = {
        "level": "critical",
        "message": message,
        "keywords": keywords,
        "nickname": nickname,
        "emergency_contact": emergency_contact,
        "action_required": True,
    }

    logger.warning(f"🚨 응급 알림 생성 | nickname={nickname} | keywords={keywords}")

    return {"emergency_alert": alert}


# ============================================================
# 노드 6: 차단 응답 (프롬프트 인젝션/유출 시도)
# ============================================================

def blocked_node(state: ConversationState) -> dict:
    """프롬프트 유출·인젝션 시도를 차단하고 고정 응답을 반환한다."""
    logger.warning(f"🚫 차단 응답 | nickname={state['nickname']} | msg={state['message'][:50]}")
    return {"response": "죄송해요, 그 질문은 답변드리기 어렵습니다. 건강에 대해 궁금한 점이 있으시면 편하게 말씀해 주세요."}


# ============================================================
# 노드 6-B: 대화 종료 (진행자가 마무리 요청)
# ============================================================

def end_conversation_node(state: ConversationState) -> dict:
    """대화를 자연스럽게 마무리하고 종료 신호를 반환한다.

    LLM·검색 없이 고정 마무리 멘트를 사용해 빠르고 안정적으로 끝낸다.
    `conversation_ended=True`로 프론트가 핸즈프리(VAD)를 멈추도록 한다.
    """
    nickname = state.get("nickname", "")
    logger.info(f"👋 대화 종료 | nickname={nickname}")
    return {
        "response": "네, 오늘 이야기는 여기까지 하겠습니다. 함께 이야기 나눠서 즐거웠어요. 다음에 또 뵙겠습니다. 건강하세요! 🙏",
        "conversation_ended": True,
    }


# ============================================================
# 노드 7: LLM 응답 생성
# ============================================================

def build_system_prompt(state: ConversationState) -> tuple[str, bool]:
    """인텐트별 시스템 프롬프트를 조립한다 (템플릿 선택 + 모든 조건부 addendum).

    generate_response_node와 스트리밍 경로(app/voice/streaming_chat.py)가
    동일 로직을 공유하도록 LLM 호출과 분리해 순수 함수로 둔다.

    Returns:
        (system_prompt, medical_referral_given) — medical_referral_given은
        이번 턴에 새로 안내했는지 여부(state 갱신용).
    """
    intent = state.get("intent", Intent.GENERAL_CHAT)
    message = state["message"]

    # 공통 컨텍스트 변수
    current_time = state.get("current_time", "")
    patient_info = _format_patient_info(state.get("patient_profile"))
    conversation_history = _format_history(state.get("conversation_history", []))
    docs = state.get("retrieved_docs", [])
    if state.get("is_voice", True):
        docs = docs[:settings.VOICE_RAG_DOCS]
    retrieved_context = _format_docs(docs)
    graph_context = state.get("graph_context", "")

    # 그래프 컨텍스트를 참고 정보에 추가
    if graph_context:
        retrieved_context = f"{retrieved_context}\n\n[건강 지식그래프]\n{graph_context}"

    # ── 인텐트별 프롬프트 선택 ──
    fmt_kwargs = dict(
        current_time=current_time,
        patient_info=patient_info,
        conversation_history=conversation_history,
        retrieved_context=retrieved_context,
    )

    prompt_map = {
        Intent.GENERAL_CHAT: prompts.GENERAL_CHAT_PROMPT,
        Intent.HEALTH_CONSULT: prompts.HEALTH_CONSULT_PROMPT,
        Intent.EMERGENCY: prompts.EMERGENCY_PROMPT,
        Intent.FOLLOWUP: prompts.FOLLOWUP_PROMPT,
        Intent.MEDICATION: prompts.MEDICATION_PROMPT,
        Intent.LIFESTYLE: prompts.LIFESTYLE_PROMPT,
    }
    template = prompt_map.get(intent, prompts.GENERAL_CHAT_PROMPT)

    # retrieved_context가 없는 프롬프트(GENERAL_CHAT, EMERGENCY)는 해당 키 제거
    if "{retrieved_context}" not in template:
        fmt_kwargs.pop("retrieved_context", None)

    system_prompt = template.format(**fmt_kwargs)

    # ── 조건부 addendum (건강 상담 계열만) ──
    turn_count = state.get("turn_count", 0)
    risk_level = state.get("risk_level", "low")
    medical_referral_given = state.get("medical_referral_given", False)

    health_intents = (Intent.HEALTH_CONSULT, Intent.MEDICATION, Intent.FOLLOWUP)

    if (
        turn_count >= 3
        and not medical_referral_given
        and intent in health_intents
        and risk_level in ("medium", "high", "critical")
    ):
        system_prompt += prompts.MEDICAL_REFERRAL_ADDENDUM
        medical_referral_given = True

    if state.get("repeated_question", False) and intent in health_intents:
        system_prompt += prompts.REPEATED_QUESTION_ADDENDUM

    if state.get("topic_drifted", False) and intent in health_intents:
        previous_topics = state.get("previous_topics", [])
        prev_topic = previous_topics[-1] if previous_topics else "이전 주제"
        system_prompt += prompts.TOPIC_DRIFT_ADDENDUM.format(previous_topic=prev_topic)

    if risk_level in ("high", "critical"):
        health_analysis = state.get("health_analysis", {})
        terms = health_analysis.get("detected_health_terms", [])
        system_prompt += prompts.HIGH_RISK_ADDENDUM.format(
            risk_level=risk_level,
            risk_terms=", ".join(terms[:5]),
        )

    # ── 전문가 검토(2026-06) 공통 지침 — 응급 외 모든 인텐트에 항상 적용 ──
    if intent != Intent.EMERGENCY:
        system_prompt += prompts.EXPERT_GUIDANCE_ADDENDUM

    # ── 정서·관계 위험 신호 감지 시: 조언 금지, 공감 + 탐색 우선 ──
    from app.graph.intent_classifier import detect_emotional_risk
    if intent != Intent.EMERGENCY and detect_emotional_risk(message):
        system_prompt += prompts.EMOTIONAL_EXPLORE_ADDENDUM
        logger.info("🫂 정서 위험 신호 감지 → EMOTIONAL_EXPLORE addendum 적용")

    is_voice = state.get("is_voice", True)

    # ── L4: 응답 다양성 주입 (음성 턴만) ──
    # 다양성 지침에는 "이번 답변은 1문장으로 짧게" 같은 게 섞여 있어, 텍스트 상세
    # 답변과 정면 충돌한다. 텍스트 턴에서는 주입하지 않는다.
    if intent != Intent.EMERGENCY and is_voice:
        intent_value = intent.value if isinstance(intent, Intent) else str(intent)
        system_prompt += prompts.build_style_addendum(intent_value)

    # ── 텍스트 직접입력 턴: 음성용 문장수 제약을 풀고 상세히 설명하게 함 ──
    # 정보성 인텐트에만 적용한다. 잡담(GENERAL_CHAT)은 텍스트여도 길게 늘어지면
    # 부자연스러우므로 제외하고, 응급(EMERGENCY)도 짧고 명확해야 하므로 제외.
    # is_voice 기본값 True — 기존 음성 경로(다수 호출부)는 아무 변화 없음.
    _TEXT_DETAIL_INTENTS = (
        Intent.HEALTH_CONSULT, Intent.MEDICATION, Intent.LIFESTYLE, Intent.FOLLOWUP,
    )
    if not is_voice and intent in _TEXT_DETAIL_INTENTS:
        system_prompt += prompts.TEXT_MODE_ADDENDUM

    # ── 후속 세부 질문: 직전 답변 복사 방지 ──
    # TEXT_MODE_ADDENDUM이 '①공감 ②원인 ③실천법 ④주의점 ⑤질문' 흐름을 지시하므로,
    # 초점을 좁히라는 이 지침은 반드시 그 뒤에 와야 덮이지 않는다.
    if state.get("same_topic_followup", False) and intent in _TEXT_DETAIL_INTENTS:
        system_prompt += prompts.FOCUSED_FOLLOWUP_ADDENDUM

    return system_prompt, medical_referral_given


async def generate_response_node(state: ConversationState) -> dict:
    """인텐트별 프롬프트 선택 + LLM 호출

    2.1B 소형 모델에 맞게 인텐트별로 분리된 짧은 프롬프트를 사용한다.
    음성 기반 챗봇에 적합한 1~3문장 응답을 유도한다.
    """
    intent = state.get("intent", Intent.GENERAL_CHAT)
    message = state["message"]
    turn_count = state.get("turn_count", 0)

    system_prompt, medical_referral_given = build_system_prompt(state)

    # LLM 호출 — 텍스트 턴은 어법이 중요해 큰 모델을 쓸 수 있다(OLLAMA_MODEL_TEXT).
    # 설정이 비어 있으면 음성과 같은 모델이라 기존 동작과 동일하다.
    llm = get_llm(is_voice=state.get("is_voice", True))
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": message},
    ]

    response = await llm.chat(messages)
    logger.info(f"💬 응답 생성 완료 | intent={intent.value} | turn={turn_count} | len={len(response)}")

    return {
        "response": response,
        "system_prompt": system_prompt,
        "medical_referral_given": medical_referral_given,
    }


# ============================================================
# 노드 7: 대화 저장
# ============================================================

async def save_conversation_node(state: ConversationState) -> dict:
    """대화 기록을 저장한다.

    두 곳에 독립적으로 저장한다:
    - chat_history(LangChain): 런타임 멀티턴 맥락 복원용 (기존 동작 유지)
    - conversation_logs: KST 타임스탬프 + 인텐트/위험도/증상 메타데이터를 남기는
      연구·분석용 로그. 한쪽이 실패해도 다른 쪽 저장에는 영향을 주지 않는다.
    """
    nickname = state["nickname"]
    message = state["message"]
    response = state.get("response", "")
    health_analysis = state.get("health_analysis", {})
    intent = state.get("intent", Intent.GENERAL_CHAT)

    metadata = {
        "intent": intent.value if isinstance(intent, Intent) else str(intent),
        "intent_confidence": state.get("intent_confidence"),
        "risk_level": state.get("risk_level", "low"),
        "detected_symptoms": state.get(
            "detected_symptoms",
            health_analysis.get("detected_health_terms", []),
        ),
        "risk_categories": [
            r["category"] for r in health_analysis.get("risk_categories", [])
        ],
        "repeated_question": state.get("repeated_question", False),
        "topic_drifted": state.get("topic_drifted", False),
    }

    store = get_langchain_store()

    # 1) 런타임 맥락용 chat_history (기존 동작)
    try:
        store.save_conversation(nickname, message, response)
    except Exception as e:
        logger.error(f"대화 저장 오류(chat_history): {e}")

    # 2) 연구·분석용 로그 (타임스탬프 + 메타데이터)
    try:
        await store.save_conversation_log(nickname, message, response, metadata)
        logger.debug(f"💾 대화 저장 완료 | nickname={nickname} | intent={metadata['intent']}")
    except Exception as e:
        logger.error(f"대화 저장 오류(conversation_logs): {e}")

    return {}


# ============================================================
# 헬퍼 함수
# ============================================================

def _format_patient_info(profile: dict | None) -> str:
    if not profile:
        return "등록된 환자 정보가 없습니다."
    lines = []
    for k, v in profile.items():
        if k != "nickname" and v:
            lines.append(f"- {k}: {v}")
    return "\n".join(lines) if lines else "기본 정보만 등록됨"


def _format_history(history: list[dict]) -> str:
    if not history:
        return "이전 대화 없음"
    parts = []
    for entry in history[-6:]:  # 최근 3쌍
        is_user = entry.get("role") == "user"
        content = entry.get("content", "")
        content = content[:200] if is_user else _condense_ai_turn(content)
        parts.append(f"{'사용자' if is_user else 'AI'}: {content}")
    return "\n".join(parts)


def _condense_ai_turn(content: str, limit: int = 50) -> str:
    """직전 AI 답변은 첫 문장(또는 앞부분)만 남긴다.

    답변 본문이 통째로 시스템 프롬프트에 들어가면, 비슷한 질문이 다시 왔을 때
    소형 모델이 검색 문서를 새로 읽는 대신 바로 위 자기 답변을 그대로 복사해버린다
    (2026-07 재현: "욕창의 원인과 원리" → "욕창의 원인"에 거의 동일한 답).
    맥락 유지에 필요한 건 "무슨 주제로 답했는가"뿐이라 첫 문장이면 충분하다.
    문자열 처리라 추가 지연은 없고, 오히려 프롬프트가 짧아진다.
    """
    text = content.strip()
    if not text:
        return ""
    # 문장부호가 있으면 첫 문장까지. 단 첫 문장이 limit보다 길면 그대로 두지 않는다
    # (TTS 후처리로 부호가 빠진 답변은 문단 전체가 '한 문장'으로 잡혀 복사 유인이 남는다).
    m = re.match(r"[^.!?…\n]*[.!?…]", text)
    if m and len(m.group()) <= limit:
        return m.group().strip()
    if len(text) <= limit:
        return text
    head = text[:limit]
    if " " in head:
        head = head[: head.rindex(" ")]
    return head + "…"


def _format_docs(docs: list[str]) -> str:
    if not docs:
        return "관련 의료 정보 없음"
    parts = []
    for i, doc in enumerate(docs[:3], 1):
        parts.append(f"[{i}] {doc}")
    return "\n\n".join(parts)


# ============================================================
# 반복 질문 감지 & 주제 이탈 감지
# ============================================================

def _detect_repeated_question(message: str, history: list[dict]) -> bool:
    """사용자가 이전에 했던 질문과 유사한 질문을 하고 있는지 감지한다.

    건강 관련 키워드가 포함된 질문만 대상으로 하며,
    겹침 비율(Overlap Coefficient ≥ 0.7)과 최소 겹침 키워드 3개를 요구한다.
    """
    if not history:
        return False

    # 건강 키워드가 없는 일상 대화는 반복 감지 대상 아님
    if not any(kw in message for kw in _HEALTH_TOPIC_KEYWORDS):
        return False

    msg_keywords = _extract_content_keywords(message)
    if len(msg_keywords) < 3:  # 키워드 2개 이하면 반복 감지 불가
        return False

    # 과거 사용자 메시지와 비교
    for entry in history:
        if entry.get("role") != "user":
            continue
        prev_keywords = _extract_content_keywords(entry.get("content", ""))
        if not prev_keywords:
            continue
        # Overlap Coefficient: 짧은 집합 대비 겹침 비율
        intersection = msg_keywords & prev_keywords
        min_size = min(len(msg_keywords), len(prev_keywords))
        if min_size >= 3 and len(intersection) >= 3 and len(intersection) / min_size >= 0.7:
            logger.info(f"🔄 반복 질문 감지 | 겹침: {intersection}")
            return True

    return False


def _detect_same_topic_followup(message: str, history: list[dict]) -> bool:
    """직전 질문과 같은 주제를 좁혀서 다시 묻는 후속 질문인지 감지한다.

    _detect_repeated_question(겹침 3개·비율 0.7)보다 느슨한 기준이다. 실제 사례인
    "욕창의 원인과 원리를 알려줘" → "욕창의 원인에 대해서 알려줘"는 조사·어미를 걷어내면
    공통 키워드가 {욕창, 원인} 2개뿐이라 반복 질문으로는 잡히지 않지만,
    직전 답변을 그대로 복사하는 문제는 똑같이 일어난다.

    완전히 동일한 질문은 치매 어르신의 진짜 '반복 질문'이므로 여기서 제외하고
    REPEATED_QUESTION_ADDENDUM(처음 듣는 것처럼 답하기)에 맡긴다.
    """
    if not history:
        return False

    # 건강 키워드 사전으로 거르지 않는다 — '욕창'처럼 사전에 없는 질환명이 실제 사례였다.
    # 상담 인텐트인지는 build_system_prompt에서 intent로 이미 걸러진다.
    prev_user = next(
        (e for e in reversed(history) if e.get("role") == "user"), None
    )
    if not prev_user:
        return False

    prev_text = prev_user.get("content", "").strip()
    if not prev_text or prev_text == message.strip():
        return False

    overlap = _extract_content_keywords(message) & _extract_content_keywords(prev_text)
    if len(overlap) >= 2:
        logger.info(f"🎯 후속 세부 질문 감지 | 겹침: {overlap}")
        return True
    return False


def _detect_topic_drift(
    message: str, recent_topic: str, history: list[dict]
) -> bool:
    """현재 메시지가 최근 건강 상담 주제에서 벗어났는지 감지한다.

    최근 '사용자 발화'에 건강 키워드가 2개 이상 있었을 때만
    주제 이탈로 판단한다 (AI 응답은 기준에서 제외).
    일상→일상 전환은 주제 이탈로 보지 않는다.
    """
    if not recent_topic or not history:
        return False

    # 최근 **사용자** 메시지가 건강 관련이었는지 확인 (AI 응답은 제외)
    recent_user_health_count = 0
    for entry in reversed(history[-4:]):
        if entry.get("role") != "user":
            continue
        content = entry.get("content", "")
        hits = sum(1 for kw in _HEALTH_TOPIC_KEYWORDS if kw in content)
        recent_user_health_count = max(recent_user_health_count, hits)

    # 최근 사용자 발화에 건강 키워드가 2개 미만이면 건강 상담이 아니었음
    if recent_user_health_count < 2:
        return False

    # 현재 메시지가 건강 이야기와 관련이 있는지 확인
    msg_has_health = any(kw in message for kw in _HEALTH_TOPIC_KEYWORDS)

    # 건강 상담 중이었는데 현재 메시지에 건강 키워드가 없고, 메시지가 충분히 긴 경우
    if not msg_has_health and len(message) > 15:
        logger.info(f"↩️ 주제 이탈 감지 | recent_topic={recent_topic}")
        return True

    return False


def _extract_content_keywords(text: str) -> set[str]:
    """텍스트에서 의미 있는 핵심어를 추출한다 (조사/어미 제거 → 어근 비교)."""
    import re
    words = re.findall(r"[가-힣]{2,}", text)
    # 일반적인 접속사·불용어·일상 동사/부사
    stopwords = {
        # 접속사·지시사
        "그래서", "그러면", "그런데", "하지만", "그리고", "때문에",
        "여기서", "거기서", "이것은", "그것은", "저것은", "어떻게",
        "알겠어", "네네네", "그래요", "그래도", "그러니", "그러나",
        # 일상 동사/부사 (반복 감지 false positive 방지)
        "이제", "지금", "나갈", "나가", "가려", "하려", "하고",
        "먹었", "먹어", "했어", "했다", "할거",
        "좋은", "좋아", "잘되",
        "너무", "정말", "조금", "그냥", "많이",
        "오늘", "내일", "어제", "아까", "요즘", "나중",
        # 일상 대화에서 흔한 동사/명사 어근 (false positive 방지)
        "얘기", "이야기", "재밌", "재미", "심심", "하나",
        "뭐가", "뭐라", "뭐든", "무슨", "어떤", "왜냐",
        "해줘", "해주", "알려", "들려", "하자", "할까",
        "같이", "혼자", "우리", "나는", "저는", "거기", "여기",
    }
    # 한국어 조사/어미 패턴 제거 → 어근 추출
    _SUFFIX_RE = re.compile(
        r"(이요|에요|아요|어요|해요|하고|인데|은데|는데|아서|어서|해서|"
        r"이가|에서|으로|에게|까지|부터|조차|마저|이나|이랑|하면|으면|"
        r"니다|습니|세요|시다|네요|지요|거든|는지|런지|ㄴ데|ㄹ까|아도|어도|"
        r"이|을|를|은|는|에|의|과|와|도|만|로|가|요|서|고|게|며|지|니|다|자|면|죠|네|데|래|든)$"
    )
    stems = set()
    for w in words:
        if w in stopwords:
            continue
        stem = _SUFFIX_RE.sub("", w)
        if len(stem) >= 2:  # 어근 2자 이상만 유의미
            stems.add(stem)
    return stems


# 건강 관련 주제 판별 키워드 (실제 건강 불만/증상 표현만)
_HEALTH_TOPIC_KEYWORDS = {
    "아프", "아파", "통증", "증상", "병원", "약", "수술", "검사",
    "진료", "치료", "질환", "질병", "피부", "혈압", "혈당",
    "당뇨", "수면", "잠", "기침", "두통", "어지러", "무릎", "허리",
    "관절", "변비", "설사", "요실금", "탈모", "갱년기",
    "난청", "골다공증", "호흡", "심장", "발톱", "손톱", "눈", "귀",
    "소화불량", "소화가 안",
}
