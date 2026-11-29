"""문장 단위 스트리밍 음성 대화 오케스트레이터.

기존 LangGraph 컴파일 그래프(app/graph/graph.py)는 건드리지 않고 우회한다.
preprocess_node/classify_intent_node/retrieve_node를 직접 호출해 동일한
전처리·검색 로직을 재사용하고, generate_response_node의 LLM 호출 부분만
스트리밍으로 바꿔 문장이 끝나는 즉시 TTS까지 합성해 yield한다.

응급/차단/종료처럼 안전이 중요하거나 응답이 고정된 인텐트는 기존 전체 그래프
(RAGQueryHandler.process_query)로 그대로 위임한다 — 응급 로직을 새로 만들지 않음.
"""

import asyncio
import re
from typing import AsyncIterator, Optional

from app.config import settings
from app.graph import ConversationState, Intent
from app.graph.nodes import (
    build_system_prompt,
    classify_intent_node,
    preprocess_node,
    retrieve_node,
    save_conversation_node,
)
from app.model import get_llm
from app.logger import get_logger

logger = get_logger(__name__)

# 안전·고정 응답 인텐트는 기존 전체 그래프로 위임 (그래프가 자체 저장하므로
# stream_voice_turn에서 또 저장하지 않는다 — 중복 저장 방지).
_FALLBACK_INTENTS = (Intent.BLOCKED, Intent.EMERGENCY, Intent.END_CONVERSATION)

# 문장 경계: 마침표/물음표/느낌표/줄임표 + 공백(또는 끝). 소수점(예: "3.5")은
# 앞이 숫자면 매칭하지 않아 분리하지 않는다.
_SENTENCE_BOUNDARY = re.compile(r"(?<!\d)([.!?…])(?=\s|$)")
# 문장부호가 한참 안 나오는 경우 다음 공백에서 강제로 잘라 첫 음성 지연을 제한한다.
_FORCE_FLUSH_CHARS = 80
# 첫 조각용 절 경계: 쉼표 + 공백. "1,000"처럼 공백이 없는 쉼표는 끊지 않는다.
_CLAUSE_BOUNDARY = re.compile(r"[,，](?=\s)")


async def _sentence_stream(
    token_iter: AsyncIterator[str], first_clause_min_chars: int = 0
) -> AsyncIterator[str]:
    """토큰 델타 스트림을 받아 완성된 문장 단위로 yield한다.

    first_clause_min_chars > 0이면 첫 조각만 문장 끝을 기다리지 않고 쉼표에서
    먼저 끊는다(그 앞이 이 글자 수 이상일 때). 첫 문장이 30~60자로 길어 TTS가
    문장 끝까지 기다리는 동안 첫 음성이 늦어지던 것을 줄인다(음성 턴 전용).
    """
    buffer = ""
    first_pending = first_clause_min_chars > 0
    async for delta in token_iter:
        buffer += delta
        while True:
            m = _SENTENCE_BOUNDARY.search(buffer)
            if m:
                cut = m.end()
                sentence, buffer = buffer[:cut].strip(), buffer[cut:]
                if sentence:
                    first_pending = False
                    yield sentence
                continue
            if first_pending:
                c = _CLAUSE_BOUNDARY.search(buffer, max(first_clause_min_chars - 1, 0))
                if c:
                    clause, buffer = buffer[:c.end()].strip(), buffer[c.end():]
                    if clause:
                        first_pending = False
                        yield clause
                    continue
            if len(buffer) >= _FORCE_FLUSH_CHARS:
                sp = buffer.rfind(" ")
                if sp >= _FORCE_FLUSH_CHARS // 2:
                    sentence, buffer = buffer[:sp].strip(), buffer[sp:]
                    if sentence:
                        yield sentence
                    continue
            break
    tail = buffer.strip()
    if tail:
        yield tail


async def stream_voice_turn(
    nickname: str, message: str, is_voice: bool = True
) -> AsyncIterator[dict]:
    """한 턴을 처리하며 문장이 완성되는 즉시 텍스트(+음성 턴이면 음성) 청크를 yield한다.

    is_voice: True면 마이크(STT) 턴 — 짧게 답하고 문장마다 TTS 합성.
              False면 키보드로 직접 입력한 텍스트 턴 — 음성 제약 없이 충분히
              자세하게 답하고, 화면에만 표시되므로 TTS는 만들지 않는다
              (긴 문단을 매번 읽어주면 오히려 방해가 됨. 기본값 True라 기존
              음성 호출부는 아무 것도 안 바꿔도 그대로 동작한다).

    yield되는 dict 형태:
        {"type": "text_chunk", "text": str, "audio": Optional[bytes]}
        {"type": "done", "conversation_ended": bool}
    """
    from app.voice import tts as voice_tts  # 지연 임포트 (순환 임포트 방지)
    from app.model.local_model import OllamaClient

    state: ConversationState = {"nickname": nickname, "message": message, "is_voice": is_voice}
    state.update(await preprocess_node(state))
    # 의도 분류·검색은 동기 함수(임베딩·DB·Neo4j)라 그대로 부르면 그동안 이벤트 루프가
    # 멈춰 다른 접속자의 스트리밍과 WS ping까지 같이 멈춘다. TTS처럼 스레드로 돌린다
    # (LangGraph 경로의 ainvoke도 동기 노드를 스레드로 돌린다).
    state.update(await asyncio.to_thread(classify_intent_node, state))

    intent = state.get("intent", Intent.GENERAL_CHAT)

    async def _maybe_synthesize(text: str) -> Optional[bytes]:
        if not is_voice:
            return None
        return await _synthesize_safe(voice_tts, text)

    if intent in _FALLBACK_INTENTS:
        from app.retriever.query_handler import get_query_handler
        result = await get_query_handler().process_query(nickname, message)
        response = result.get("response", "")
        if response:
            audio = await _maybe_synthesize(response)
            yield {"type": "text_chunk", "text": response, "audio": audio}
        yield {"type": "done", "conversation_ended": result.get("conversation_ended", False)}
        return

    if intent != Intent.GENERAL_CHAT:
        state.update(await asyncio.to_thread(retrieve_node, state))

    system_prompt, medical_referral_given = build_system_prompt(state)
    state["system_prompt"] = system_prompt
    state["medical_referral_given"] = medical_referral_given

    # 음성 턴은 지연이, 텍스트 턴은 어법이 중요해 모델을 나눌 수 있다.
    # OLLAMA_MODEL_TEXT가 비어 있으면 둘 다 같은 모델(기존 동작).
    llm = get_llm(is_voice=is_voice)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": message},
    ]
    # 텍스트 턴은 음성용 1~3문장 제약이 없어 답이 길어질 수 있으므로 토큰 상한을 넉넉히.
    max_tokens = None if is_voice else settings.LLM_MAX_TOKENS_TEXT

    full_response_parts: list[str] = []
    if hasattr(llm, "chat_stream"):
        token_iter = llm.chat_stream(messages, max_tokens=max_tokens)
        first_clause = settings.VOICE_FIRST_CHUNK_MIN_CHARS if is_voice else 0
        async for sentence in _sentence_stream(token_iter, first_clause):
            sentence = OllamaClient._postprocess_exaone(sentence)
            if not sentence:
                continue
            full_response_parts.append(sentence)
            audio = await _maybe_synthesize(sentence)
            yield {"type": "text_chunk", "text": sentence, "audio": audio}
    else:
        # OpenAIModel 등 스트리밍 미지원 백엔드 폴백 — 한 번에 받아 단일 청크로.
        response = await llm.chat(messages, max_tokens=max_tokens)
        if response:
            full_response_parts.append(response)
            audio = await _maybe_synthesize(response)
            yield {"type": "text_chunk", "text": response, "audio": audio}

    full_response = " ".join(full_response_parts).strip()
    state["response"] = full_response
    logger.info(f"💬 스트리밍 응답 완료 | intent={intent.value} | len={len(full_response)}")

    await save_conversation_node(state)

    yield {"type": "done", "conversation_ended": False}


async def _synthesize_safe(voice_tts_module, text: str) -> Optional[bytes]:
    """TTS 합성 실패해도 텍스트 청크는 보낼 수 있도록 예외를 흡수한다.

    synthesize()는 동기(blocking) HTTP 호출이라 그대로 await하면 이벤트 루프를
    막아 동시 접속자 전원의 WS ping이 끊긴다(부하 시 연결 끊김의 주원인).
    asyncio.to_thread로 워커 스레드에 떠넘겨 루프를 계속 응답 가능하게 둔다.
    """
    try:
        audio, _media_type = await asyncio.to_thread(voice_tts_module.synthesize, text)
        return audio
    except Exception as e:  # noqa: BLE001
        logger.error(f"문장 TTS 합성 오류(텍스트만 전달): {e}")
        return None
