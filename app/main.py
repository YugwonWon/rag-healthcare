"""
FastAPI 메인 서버
치매노인 맞춤형 헬스케어 RAG 챗봇 API
"""

import asyncio
import csv
import io
import secrets
import time
from datetime import datetime
from pathlib import Path as _Path
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import (
    FastAPI, HTTPException, Depends, Request, Security, UploadFile, File, Form,
    WebSocket, WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.security.api_key import APIKeyHeader
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import settings
from app.utils import get_kst_now, get_kst_datetime_str
from app.model import get_llm
from app.langchain_store import get_langchain_store
from app.retriever import get_query_handler
from app.healthcare import SymptomTracker, MedicationReminder, DailyRoutineManager
from app.logger import init_logging, get_logger, log_startup_info, log_request, log_response

# 로깅 초기화
init_logging()
logger = get_logger(__name__)

# LangChain 스토어 (pgvector)
_langchain_store = None

def get_store():
    global _langchain_store
    if _langchain_store is None:
        _langchain_store = get_langchain_store()
    return _langchain_store


# 요청/응답 모델
class ChatRequest(BaseModel):
    """채팅 요청"""
    nickname: str = Field(..., description="사용자 닉네임", min_length=1, max_length=50)
    message: str = Field(..., description="사용자 메시지", min_length=1)
    include_history: bool = Field(default=True, description="대화 기록 포함 여부")


class ChatResponse(BaseModel):
    """채팅 응답"""
    response: str
    nickname: str
    timestamp: str
    intent: Optional[str] = None  # LangGraph 의도 분류 결과
    symptom_alert: Optional[dict] = None
    medication_reminders: Optional[list[str]] = None
    routine_status: Optional[str] = None
    health_analysis: Optional[dict] = None  # NER + N-gram 기반 건강 분석 결과
    emergency_alert: Optional[dict] = None  # 위급 상황 알림
    conversation_ended: bool = False  # 대화 종료 신호 (프론트가 핸즈프리 중단)


class GreetingRequest(BaseModel):
    """인사말 요청"""
    nickname: str = Field(..., description="사용자 닉네임")


class GreetingResponse(BaseModel):
    """인사말 응답"""
    greeting: str
    nickname: str
    timestamp: str
    suggestions: list[str] = []


class PatientProfileRequest(BaseModel):
    """환자 프로필 요청"""
    nickname: str
    name: Optional[str] = None
    age: Optional[int] = None
    conditions: Optional[str] = None  # 쉼표로 구분된 상태/질환
    emergency_contact: Optional[str] = None
    notes: Optional[str] = None
    health_info_consent: Optional[bool] = None


class DocumentRequest(BaseModel):
    """문서 추가 요청"""
    documents: list[str]
    metadatas: Optional[list[dict]] = None


class TTSRequest(BaseModel):
    """음성 합성 요청"""
    text: str = Field(..., min_length=1, description="합성할 텍스트")
    speed: Optional[float] = Field(default=None, description="말하기 속도(미지정 시 설정값)")


class HealthStatusResponse(BaseModel):
    """건강 상태 응답"""
    status: str
    stats: dict
    llm_available: bool


# 전역 인스턴스
symptom_tracker = SymptomTracker()
medication_reminder = MedicationReminder()
routine_manager = DailyRoutineManager()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """애플리케이션 생명주기 관리"""
    # 시작 시 로그 기록
    config_info = {
        "OLLAMA_MODEL": settings.OLLAMA_MODEL,
        "EMBEDDING_MODEL": settings.EMBEDDING_MODEL,
        "RAG_TOP_K": settings.RAG_TOP_K,
    }
    log_startup_info(logger, settings.APP_NAME, settings.APP_VERSION, config_info)
    
    # LangChain store 연결 풀 초기화 (PostgreSQL)
    store = get_store()
    await store.init_pool()
    logger.info("🐘 PostgreSQL 연결 풀 초기화 완료")

    # 연구·분석용 대화 로그 테이블 보장 (idempotent)
    await store.ensure_analytics_schema()
    await store.ensure_profile_consent_column()
    await store.ensure_sessions_schema()
    
    # pgvector에 문서가 0개이면 healthcare_docs 자동 로드
    try:
        pg_stats = await store.get_stats()
        doc_count = pg_stats.get("documents", 0)
        logger.info(f"📚 pgvector 문서 수: {doc_count}")
        
        if doc_count == 0:
            from pathlib import Path
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_community.document_loaders import TextLoader
            
            docs_dir = Path(__file__).parent.parent / "data" / "healthcare_docs"
            conv_dir = Path(__file__).parent.parent / "data" / "conversations"
            
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000, chunk_overlap=200,
                separators=["\n---\n", "\n\n", "\n", " "]
            )
            
            all_docs = []
            
            # healthcare_docs 로드
            if docs_dir.exists():
                txt_files = sorted(docs_dir.glob("*.txt"))
                logger.info(f"📂 healthcare_docs 자동 로드: {len(txt_files)}개 파일")
                for txt_file in txt_files:
                    try:
                        loader = TextLoader(str(txt_file), encoding="utf-8")
                        docs = loader.load()
                        for doc in docs:
                            doc.metadata["category"] = "healthcare_docs"
                            doc.metadata["source_name"] = txt_file.stem
                        all_docs.extend(splitter.split_documents(docs))
                    except Exception as e:
                        logger.warning(f"파일 로드 실패: {txt_file.name} - {e}")
            
            # conversations 로드
            if conv_dir.exists():
                conv_files = sorted(conv_dir.glob("*.txt"))
                logger.info(f"📂 conversations 자동 로드: {len(conv_files)}개 파일")
                for txt_file in conv_files:
                    try:
                        loader = TextLoader(str(txt_file), encoding="utf-8")
                        docs = loader.load()
                        for doc in docs:
                            doc.metadata["category"] = "conversations"
                            doc.metadata["source_name"] = txt_file.stem
                        all_docs.extend(splitter.split_documents(docs))
                    except Exception as e:
                        logger.warning(f"파일 로드 실패: {txt_file.name} - {e}")
            
            # pgvector에 배치 로드
            if all_docs:
                batch_size = 50
                loaded = 0
                for i in range(0, len(all_docs), batch_size):
                    batch = all_docs[i:i + batch_size]
                    try:
                        store.vectorstore.add_documents(batch)
                        loaded += len(batch)
                    except Exception as e:
                        logger.warning(f"배치 로드 실패: {e}")
                logger.info(f"✅ pgvector 자동 로드 완료: {loaded}/{len(all_docs)}개 청크")
    except Exception as e:
        logger.warning(f"pgvector 문서 자동 로드 실패 (비필수): {e}")

    if settings.GRAPHRAG_ENABLED:
        try:
            from app.knowledge_graph.health_kg import get_neo4j_kg
            kg = get_neo4j_kg()
            stats = kg.get_stats()
            logger.info(f"🧠 Neo4j Knowledge Graph 초기화 완료 | 노드={stats['node_count']}, 엣지={stats['edge_count']}")
        except Exception as e:
            logger.warning(f"Neo4j Knowledge Graph 초기화 실패 (비필수): {e}")
    else:
        logger.info("🧠 GraphRAG 비활성 — Neo4j에 접속하지 않는다(GRAPHRAG_ENABLED=false)")

    # 음성 STT 모델 워밍업 (백그라운드 — 앱은 즉시 응답, 첫 음성 요청의 콜드스타트 방지)
    if settings.VOICE_ENABLED:
        async def _warm_stt():
            try:
                from app.voice import stt as _voice_stt
                await asyncio.to_thread(_voice_stt.warmup)
            except Exception as e:
                logger.warning(f"STT 워밍업 태스크 오류(비필수): {e}")
        asyncio.create_task(_warm_stt())
        logger.info("🎙️ STT 모델 워밍업 시작(백그라운드)")

    # LLM(Ollama) + 임베딩 워밍업 (백그라운드 — 재기동·장시간 유휴 후 첫 대화의
    # 콜드스타트 방지). 짧은 프롬프트를 1토큰만 생성시켜 모델을 GPU에 상주시키고,
    # KURE 임베딩도 한 번 태워 둔다. keep_alive=-1로 이후 유휴 언로드도 막는다.
    async def _warm_llm():
        try:
            from app.model import get_llm
            llm = get_llm()
            await llm.chat(
                [{"role": "user", "content": "안녕"}],
                max_tokens=1,
                keep_alive=-1,
            )
            # 텍스트 전용 모델이 따로 있으면 그것도 상주시킨다. 안 그러면 5분
            # 유휴 후 언로드돼 텍스트 첫 질문이 16.5초(로드 포함) 걸린다 —
            # 상주 시 8.9초. 두 모델 합쳐 9.0GB로 32GB 중 여유가 충분하다.
            llm_text = get_llm(is_voice=False)
            if llm_text is not llm:
                await llm_text.chat(
                    [{"role": "user", "content": "안녕"}],
                    max_tokens=1,
                    keep_alive=-1,
                )
            try:
                get_langchain_store().search_documents("워밍업", k=1)
            except Exception:
                pass
            # 의도 분류 프로토타입도 미리 임베딩해 둔다(첫 분류에서 수십 개를
            # 한꺼번에 임베딩하느라 느려지는 것을 방지).
            try:
                from app.graph.intent_prototypes import build_prototypes
                build_prototypes()
            except Exception:
                pass
            # GraphRAG 노드 임베딩 인덱스도 미리 만든다. 안 그러면 재기동 뒤 첫 건강
            # 질문이 노드 1,388개를 임베딩하느라 10초 넘게 걸린다(실측 2026-11).
            if settings.GRAPHRAG_ENABLED:
                try:
                    from app.knowledge_graph import get_graph_rag
                    await asyncio.to_thread(get_graph_rag)
                except Exception:
                    pass
            logger.info("🔥 LLM/임베딩 워밍업 완료 — 첫 대화 콜드스타트 제거")
        except Exception as e:
            logger.warning(f"LLM 워밍업 태스크 오류(비필수): {e}")
    asyncio.create_task(_warm_llm())
    logger.info("🔥 LLM 모델 워밍업 시작(백그라운드)")

    yield
    
    # 종료 시
    store = get_store()
    await store.close_pool()
    logger.info("🐘 PostgreSQL 연결 풀 종료")
    logger.info("👋 서버 종료...")


# FastAPI 앱 초기화
# docs_url=None — Swagger UI 비활성화(공개 URL에서 API 구조 노출 방지)
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="치매노인을 위한 맞춤형 헬스케어 RAG 챗봇 API",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

# CORS 설정
_allowed_origins = [o.strip() for o in settings.ALLOWED_ORIGINS.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 클라이언트 API 키 게이트 — CLIENT_API_KEY 설정 시 모든 요청 검증.
# /health 는 워치독·Render 헬스체크를 위해 항상 통과.
# 이 키는 서버끼리 부르는 경로에만 쓴다. 브라우저에서 직접 부르는 경로는 JS에
# 키를 실을 수 없으므로 여기서 빼고, 각 핸들러가 자기 방식으로 요청자를 확인한다.
# (정상적인 WS 업그레이드는 이 HTTP 미들웨어를 타지 않지만, 중간 프록시가 Upgrade
#  헤더를 빼먹으면 일반 HTTP로 떨어질 수 있어 /ws도 명시해 둔다.)
_GATE_EXEMPT_PREFIXES = ("/doctor", "/ws", "/session", "/admin")

# 아래는 경로가 정확히 일치할 때만 면제한다. 접두어로 두면 "/profile/me"가
# "/profile/melon" 같은 닉네임까지 함께 열어 준다.
_GATE_EXEMPT_PATHS = frozenset({"/profile/me"})


def _secret_matches(given: Optional[str], expected: str) -> bool:
    """비밀값을 일정한 시간으로 비교한다. 일반 != 는 처음 틀린 글자에서 멈추므로
    응답 시간 차이로 값을 한 글자씩 알아낼 여지가 생긴다. 기대값이 비어 있으면
    무조건 거부해 설정 누락이 곧 개방으로 이어지지 않게 한다."""
    if not given or not expected:
        return False
    return secrets.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


@app.middleware("http")
async def client_api_key_gate(request: Request, call_next):
    if settings.CLIENT_API_KEY:
        path = request.url.path
        if (path not in ("/health", "/")
                and path not in _GATE_EXEMPT_PATHS
                and not path.startswith(_GATE_EXEMPT_PREFIXES)):
            key = request.headers.get("X-API-Key", "")
            if not _secret_matches(key, settings.CLIENT_API_KEY):
                from fastapi.responses import JSONResponse
                return JSONResponse(status_code=401, content={"detail": "Invalid API key"})
    return await call_next(request)


# 관리자 API 키 인증
_api_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)

async def require_admin_key(key: str = Security(_api_key_header)):
    if not _secret_matches(key, settings.ADMIN_API_KEY):
        raise HTTPException(status_code=403, detail="관리자 키가 필요합니다.")


# 관리자 비밀번호 인증 (교수/연구자용 관리 화면 — 대화 기록 CSV 다운로드)
_admin_pw_header = APIKeyHeader(name="X-Admin-Password", auto_error=False)

async def require_admin_password(pw: str = Security(_admin_pw_header)):
    if not _secret_matches(pw, settings.ADMIN_PASSWORD):
        raise HTTPException(status_code=401, detail="관리자 비밀번호가 올바르지 않습니다.")
    return True


# 헬스체크가 이보다 오래 걸리면 조용히 넘기지 않는다. DB나 LLM이 막히기 시작하면
# 200을 주면서 느려지는 구간이 먼저 오므로, 그때를 놓치지 않으려는 값이다.
_HEALTH_SLOW_MS = 2000

# 구성 요소별 마지막 상태. 상태가 바뀔 때만 기록해 같은 줄이 쌓이지 않게 한다.
_health_last: dict[str, bool] = {}


def _report_health(component: str, ok: bool, detail: str = "") -> None:
    """구성 요소 상태가 바뀐 순간에만 남긴다 — 고장 시각과 복구 시각이 로그에 정확히 찍힌다."""
    if _health_last.get(component) == ok:
        return
    first = component not in _health_last
    _health_last[component] = ok
    if not ok:
        logger.error(f"🔴 {component} 이상{f' — {detail}' if detail else ''}")
    elif not first:
        logger.info(f"🟢 {component} 복구됨")


# 요청/응답 로깅 미들웨어
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """요청/응답 로깅. 헬스체크는 정상일 때만 조용히 넘긴다.

    워치독이 60초마다, 프론트가 그보다 자주 /health를 부른다. 그대로 찍으면
    로그의 대부분이 헬스체크가 되어 정작 봐야 할 것이 묻힌다. 그래서 정상
    응답은 남기지 않고, 실패하거나 느려질 때만 남긴다 — 조용하다는 것이 곧
    정상이라는 뜻이 되게 한다."""
    start_time = time.time()

    quiet = request.url.path in ("/health", "/")
    if not quiet:
        log_request(logger, request.method, request.url.path)

    response = await call_next(request)

    duration_ms = (time.time() - start_time) * 1000
    if quiet and response.status_code == 200 and duration_ms < _HEALTH_SLOW_MS:
        return response
    if quiet:
        logger.warning(
            f"헬스체크 이상 | {request.method} {request.url.path} | "
            f"status={response.status_code} | {duration_ms:.0f}ms")
        return response

    log_response(logger, request.method, request.url.path, response.status_code, duration_ms)
    return response


# 의존성
def get_handler():
    return get_query_handler()


# 엔드포인트
@app.get("/")
async def root():
    """루트 엔드포인트"""
    return {
        "message": f"{settings.APP_NAME}에 오신 것을 환영합니다!",
        "version": settings.APP_VERSION,
        "status": "running"
    }


@app.get("/health", response_model=HealthStatusResponse)
async def health_check():
    """
    헬스 체크 엔드포인트
    """
    # 공개 경로라 누구나 부른다. 환자 수·대화 수는 실제 대상이 있다는 신호가 되므로
    # 여기서 내보내지 않는다(필요하면 키가 걸린 /stats에서 본다). 문서 수는 지식
    # 베이스 크기일 뿐이고 Render 프론트가 상태 표시에 쓴다.
    stats = {"documents": 0}
    
    try:
        store = get_store()
        pg_stats = await store.get_stats()
        if pg_stats.get("postgres_enabled") and "error" not in pg_stats:
            stats["documents"] = pg_stats.get("documents", 0)
            stats["store"] = "pgvector"
            _report_health("데이터베이스", True)
        else:
            _report_health("데이터베이스", False, str(pg_stats.get("error", "통계 없음"))[:120])
    except Exception as e:
        _report_health("데이터베이스", False, str(e)[:120])

    # LLM 가용성 체크
    llm = get_llm()
    llm_available = await llm.is_available()
    _report_health("LLM", llm_available, "Ollama 응답 없음")
    
    return HealthStatusResponse(
        status="healthy",
        stats=stats,
        llm_available=llm_available
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    handler=Depends(get_handler)
):
    """
    채팅 엔드포인트
    닉네임 기반 개인화된 대화 처리
    
    NER + N-gram 기반 건강 위험 신호 감지 전처리 적용:
    1. 건강 관련 용어 개체명 인식 (NER)
    2. 태깅된 용어 전후 5단어 N-gram 추출
    3. 규칙 기반 건강 위험 신호 감지
    4. 향상된 쿼리로 RAG 검색 수행
    """
    try:
        # 1. 증상 분석
        symptom_analysis = symptom_tracker.analyze_message(
            request.nickname,
            request.message
        )
        
        # 2. RAG 기반 응답 생성 (NER + N-gram 전처리 포함)
        # /chat은 키보드로 입력한 텍스트 턴이다(Gradio·프론트 텍스트 입력).
        # is_voice=False로 넘겨야 텍스트용 상세 응답과 텍스트 전용 모델이 적용된다.
        result = await handler.process_query(
            nickname=request.nickname,
            query=request.message,
            include_history=request.include_history,
            is_voice=False,
        )
        
        # 응답 추출 (dict 형태로 반환됨)
        response = result.get("response", "") if isinstance(result, dict) else result
        health_analysis = result.get("health_analysis") if isinstance(result, dict) else None
        intent = result.get("intent") if isinstance(result, dict) else None
        emergency_alert = result.get("emergency_alert") if isinstance(result, dict) else None
        
        # 3. 복약 알림 확인
        med_reminders = medication_reminder.check_and_send_reminders(request.nickname)
        
        # 4. 루틴 상태 (설정에서 활성화된 경우에만)
        routine_status = None
        if settings.DAILY_ROUTINE_TRACKING:
            routine_status = routine_manager.generate_routine_message(request.nickname)
        
        # 5. 위험 증상 감지 시 경고 추가
        if symptom_analysis.get("needs_attention"):
            recommendations = symptom_analysis.get("recommendations", [])
            if recommendations:
                response += "\n\n" + "\n".join(recommendations)
        
        return ChatResponse(
            response=response,
            nickname=request.nickname,
            timestamp=get_kst_now().isoformat(),
            intent=intent,
            symptom_alert=symptom_analysis if symptom_analysis.get("detected_symptoms") else None,
            medication_reminders=med_reminders if med_reminders else None,
            routine_status=routine_status,
            health_analysis=health_analysis,
            emergency_alert=emergency_alert,
            conversation_ended=result.get("conversation_ended", False) if isinstance(result, dict) else False,
        )
    
    except Exception as e:
        logger.error(f"채팅 처리 중 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"채팅 처리 중 오류: {str(e)}")


# ==========================================
# 음성 (STT / TTS / 음성 채팅)
# ==========================================
# 음성 의존성(faster-whisper / MeloTTS)은 지연 로딩이라 미설치 시 503을 반환한다.

async def _save_upload_to_tempfile(audio: UploadFile) -> str:
    import os as _os
    import tempfile as _tf
    suffix = _os.path.splitext(audio.filename or "")[1] or ".wav"
    data = await audio.read()
    with _tf.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        return f.name


@app.post("/stt")
async def speech_to_text(
    audio: UploadFile = File(...),
    language: Optional[str] = Form(None),
):
    """음성 → 텍스트(전사). 온디바이스 Whisper."""
    if not settings.VOICE_ENABLED:
        raise HTTPException(status_code=503, detail="음성 기능이 비활성화되어 있습니다.")
    import os as _os
    from app.voice import stt as voice_stt
    path = await _save_upload_to_tempfile(audio)
    try:
        text = voice_stt.transcribe(path, language=language)
        return {"text": text}
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"STT 엔진이 설치되지 않았습니다: {e}")
    except Exception as e:
        logger.error(f"STT 처리 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"STT 처리 오류: {str(e)}")
    finally:
        try:
            _os.remove(path)
        except OSError:
            pass


def _truncate_for_tts(text: str, max_chars: Optional[int] = None) -> str:
    """음성 답변은 짧아야 듣기 좋고 자동재생도 안정적이다. (대화창엔 전체 표시됨)

    cap(기본 240, settings.TTS_MAX_CHARS): 노인 음성 UX는 1~3문장+유도질문이면 충분하고,
    길수록 ① 재생이 길어지고 ② base64 data URL 이 커져(>2MB) Gradio Textbox 전달 중
    손상→자동재생 실패가 관찰됨(2026-06: 2.6MB에서 new Audio가 즉시 ended 발생).
    그래서 문장 경계에서 짧게 끊어 작은 오디오를 만든다. 240자(16kHz)≈약 1.4MB로 안정권.
    max_chars 초과 시 마지막 문장 경계에서 자른다. .env로 재빌드 없이 조정 가능."""
    if max_chars is None:
        max_chars = settings.TTS_MAX_CHARS
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    head = text[:max_chars]
    cut = max(head.rfind("."), head.rfind("?"), head.rfind("!"),
              head.rfind("…"), head.rfind("\n"))
    return head[:cut + 1] if cut >= max_chars // 2 else head


@app.post("/tts")
async def text_to_speech(request: TTSRequest):
    """텍스트 → 음성(WAV). 한국어 MeloTTS."""
    if not settings.VOICE_ENABLED:
        raise HTTPException(status_code=503, detail="음성 기능이 비활성화되어 있습니다.")
    text = _truncate_for_tts(request.text)
    if not text:
        raise HTTPException(status_code=400, detail="text가 비어 있습니다.")
    from app.voice import tts as voice_tts
    try:
        audio, media_type = voice_tts.synthesize(text, speed=request.speed)
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"TTS 엔진이 설치되지 않았습니다: {e}")
    except Exception as e:
        logger.error(f"TTS 처리 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"TTS 처리 오류: {str(e)}")
    return Response(content=audio, media_type=media_type)


@app.post("/voice-chat")
async def voice_chat(
    audio: UploadFile = File(...),
    nickname: str = Form(...),
    handler=Depends(get_handler),
):
    """음성 채팅: 음성 전사 → 기존 대화 파이프라인 → 응답 텍스트 반환.

    전사 텍스트를 함께 반환해 화면에 표시(STT 오인식 확인). 음성 출력(TTS)은
    프론트가 응답 텍스트로 /tts를 호출하거나 재생 버튼에서 처리한다.
    """
    if not settings.VOICE_ENABLED:
        raise HTTPException(status_code=503, detail="음성 기능이 비활성화되어 있습니다.")
    import os as _os
    from app.voice import stt as voice_stt
    path = await _save_upload_to_tempfile(audio)
    try:
        transcript = voice_stt.transcribe(path)
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"STT 엔진이 설치되지 않았습니다: {e}")
    except Exception as e:
        logger.error(f"음성 전사 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"음성 전사 오류: {str(e)}")
    finally:
        try:
            _os.remove(path)
        except OSError:
            pass

    if not transcript:
        return {"transcript": "", "response": "죄송해요, 잘 못 들었어요. 다시 한 번 말씀해 주시겠어요?",
                "intent": None, "emergency_alert": None}

    # 전사 텍스트를 기존 대화 파이프라인에 그대로 투입 (응급 감지 등 그래프 로직 포함)
    result = await handler.process_query(nickname=nickname, query=transcript, include_history=True)
    response = result.get("response", "") if isinstance(result, dict) else result
    # 음성 채팅은 화면에 보이는 텍스트와 실제로 들리는 음성이 반드시 같아야 한다.
    # 프론트가 이 response를 그대로 화면에 표시하고 그대로 /tts에도 넘기므로,
    # 여기서 미리 잘라두면 화면·음성 모두 같은(잘린) 텍스트를 쓰게 돼 어긋나지 않는다
    # (이전엔 화면=전체, /tts 내부에서만 240자로 잘려 음성=일부만 나오는 불일치가 있었음).
    response = _truncate_for_tts(response)
    intent = result.get("intent") if isinstance(result, dict) else None
    emergency_alert = result.get("emergency_alert") if isinstance(result, dict) else None
    conversation_ended = result.get("conversation_ended", False) if isinstance(result, dict) else False
    return {
        "transcript": transcript,
        "response": response,
        "intent": intent,
        "emergency_alert": emergency_alert,
        "conversation_ended": conversation_ended,
    }


def _write_bytes_to_tempfile(data: bytes, suffix: str = ".wav") -> str:
    import tempfile as _tf
    with _tf.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        return f.name


@app.websocket("/ws/voice-chat")
async def ws_voice_chat(websocket: WebSocket, ticket: str = "", token: str = "", nickname: str = ""):
    """저지연 음성/텍스트 대화 WebSocket.

    신규 same-origin 프론트(`/doctor`) 전용 경로 — 브라우저가 백엔드에 직접 연결해
    기존 Gradio 경로의 이중 홉(브라우저→Gradio서버→ngrok→백엔드)을 없앤다.
    문장이 완성되는 즉시 텍스트+음성을 보내 응답 전체를 기다리지 않아도 된다.
    기존 /chat, /voice-chat, /tts 엔드포인트는 그대로 두며 이 경로는 완전히 추가됨.

    클라이언트→서버:
      - binary 프레임: 한 발화 전체의 WAV (음성 턴)
      - text 프레임(JSON): {"type": "text", "text": "..."}  (텍스트 턴)
    서버→클라이언트(모두 text JSON, 오디오는 바로 뒤따르는 binary 프레임):
      - {"type": "transcript", "text": "..."}       (음성 턴만, STT 끝나는 즉시)
      - {"type": "text_chunk", "text": "...", "has_audio": bool}  (+ binary WAV)
      - {"type": "done", "conversation_ended": bool}
      - {"type": "error", "detail": "..."}
    """
    await websocket.accept()

    # 신원은 티켓에서 얻는다. token 인자는 티켓 도입 이전 프론트를 위한 폴백이고,
    # nickname은 게이트를 끄고 돌리는 개발 환경 전용이라 운영에서는 통하지 않는다.
    resolved = _redeem_ws_ticket(ticket) if ticket else None
    if not resolved and token:
        resolved = await get_store().resolve_session(token)
    if not resolved:
        if settings.CLIENT_API_KEY or not nickname:
            await websocket.send_json({
                "type": "error", "detail": "세션이 만료되었습니다. 다시 시작해 주세요."})
            await websocket.close(code=1008)
            return
        resolved = nickname                      # 개발 환경 폴백
    nickname = resolved

    if not settings.VOICE_ENABLED:
        await websocket.send_json({"type": "error", "detail": "음성 기능이 비활성화되어 있습니다."})
        await websocket.close()
        return

    import os as _os
    from app.voice import stt as voice_stt
    from app.voice.streaming_chat import stream_voice_turn

    try:
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            message_text: Optional[str] = None
            # bytes(마이크 녹음) 프레임=음성 턴, text(키보드 입력) 프레임=텍스트 턴.
            # 음성은 짧게 답하고 문장마다 TTS, 텍스트는 길게 답하고 TTS 생략(streaming_chat 참고).
            is_voice = msg.get("bytes") is not None
            if msg.get("bytes") is not None:
                path = _write_bytes_to_tempfile(msg["bytes"])
                try:
                    # transcribe()는 동기(blocking) HTTP 호출 — 그대로 await 없이
                    # 부르면 이벤트 루프를 막아 다른 접속자 WS가 끊긴다. 스레드로 분리.
                    import asyncio as _asyncio
                    transcript = await _asyncio.to_thread(voice_stt.transcribe, path)
                except Exception as e:
                    logger.error(f"WS 음성 전사 오류: {e}", exc_info=True)
                    await websocket.send_json({"type": "error", "detail": f"음성 전사 오류: {e}"})
                    continue
                finally:
                    try:
                        _os.remove(path)
                    except OSError:
                        pass
                if not transcript:
                    await websocket.send_json({
                        "type": "text_chunk",
                        "text": "죄송해요, 잘 못 들었어요. 다시 한 번 말씀해 주시겠어요?",
                        "has_audio": False,
                    })
                    await websocket.send_json({"type": "done", "conversation_ended": False})
                    continue
                await websocket.send_json({"type": "transcript", "text": transcript})
                message_text = transcript
            elif msg.get("text") is not None:
                import json as _json
                try:
                    payload = _json.loads(msg["text"])
                    message_text = payload.get("text", "")
                except (ValueError, AttributeError):
                    message_text = None

            if not message_text:
                continue

            try:
                async for chunk in stream_voice_turn(nickname, message_text, is_voice=is_voice):
                    if chunk["type"] == "text_chunk":
                        audio = chunk.get("audio")
                        await websocket.send_json({
                            "type": "text_chunk",
                            "text": chunk["text"],
                            "has_audio": audio is not None,
                        })
                        if audio:
                            await websocket.send_bytes(audio)
                    elif chunk["type"] == "done":
                        await websocket.send_json({
                            "type": "done",
                            "conversation_ended": chunk.get("conversation_ended", False),
                        })
            except Exception as e:
                logger.error(f"WS 대화 처리 오류: {e}", exc_info=True)
                await websocket.send_json({"type": "error", "detail": f"대화 처리 오류: {e}"})

    except WebSocketDisconnect:
        logger.info(f"WS 음성 대화 연결 종료 | nickname={nickname}")


@app.post("/greeting", response_model=GreetingResponse)
async def get_greeting(
    request: GreetingRequest,
    handler=Depends(get_handler)
):
    """
    개인화된 인사말 생성
    이전 대화 기반 후속 질문 포함
    """
    try:
        greeting = await handler.generate_greeting(request.nickname)
        
        # 루틴 추적 활성화된 경우에만 제안 생성
        suggestions = []
        if settings.DAILY_ROUTINE_TRACKING:
            suggestions = routine_manager.get_activity_suggestions(request.nickname)
        
        return GreetingResponse(
            greeting=greeting,
            nickname=request.nickname,
            timestamp=get_kst_now().isoformat(),
            suggestions=suggestions
        )
    
    except Exception as e:
        logger.error(f"인사말 생성 중 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"인사말 생성 중 오류: {str(e)}")


@app.post("/profile")
async def save_profile(request: PatientProfileRequest):
    """
    환자 프로필 저장 (PostgreSQL)
    """
    try:
        # 동의를 명시적으로 끈 경우(False), 건강정보(질환·특이사항)는 무조건 비운다.
        # None(미지정)은 "동의 상태 변경 없음"이라 건강정보를 건드리지 않는다.
        clear_health_info = request.health_info_consent is False

        profile_data = {
            "nickname": request.nickname,
            "name": request.name,
            "age": request.age,
            "conditions": None if clear_health_info else request.conditions,
            "emergency_contact": request.emergency_contact,
            "notes": None if clear_health_info else request.notes,
            "health_info_consent": request.health_info_consent,
            "updated_at": get_kst_now().isoformat()
        }

        # None 값 제거 — 단, 건강정보를 지우는 경우엔 conditions/notes의 None을
        # 그대로 보존해야 store.save_profile()이 실제로 지울 수 있다.
        keep_none_keys = {"conditions", "notes"} if clear_health_info else set()
        profile_data = {
            k: v for k, v in profile_data.items()
            if v is not None or k in keep_none_keys
        }

        # 스토어 저장 (pgvector)
        store = get_store()
        success = await store.save_profile(request.nickname, profile_data, clear_health_info=clear_health_info)
        if not success:
            raise Exception("PostgreSQL 저장 실패")
        logger.info(f"프로필 저장 (PostgreSQL): {request.nickname}")
        
        # 루틴 초기화
        routine_manager.initialize_routine(request.nickname)
        
        return {
            "status": "success",
            "message": f"{request.nickname}님의 프로필이 저장되었습니다.",
            "profile": profile_data,
            "store": "postgresql"
        }
    
    except Exception as e:
        logger.error(f"프로필 저장 오류: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"프로필 저장 중 오류: {str(e)}")



# ==========================================
# 브라우저 세션 — 닉네임을 경로에서 걷어내기 위한 최소 신원
# ==========================================

class SessionRequest(BaseModel):
    """세션 발급 요청 — 시작 화면에서 적은 닉네임."""
    nickname: str


class LinkRedeemRequest(BaseModel):
    """다른 기기 연결 코드 사용 요청."""
    code: str = Field(..., min_length=8, max_length=128)


class AdminLinkRequest(BaseModel):
    """연구진이 참여자에게 연결 코드를 발급해 줄 때 쓰는 요청."""
    nickname: str


_session_header = APIKeyHeader(name="X-Session-Token", auto_error=False)


async def require_session(token: str = Security(_session_header)) -> str:
    """세션 토큰을 닉네임으로 푼다. 실패하면 401.

    이 의존성을 쓰는 엔드포인트는 경로나 본문에서 닉네임을 받지 않는다. 받는
    순간 "남의 닉네임을 적으면 남의 자료가 나오는" 문제가 되돌아온다."""
    nickname = await get_store().resolve_session(token or "")
    if not nickname:
        raise HTTPException(status_code=401, detail="세션이 만료되었습니다. 다시 시작해 주세요.")
    return nickname


_NICKNAME_MAX_LEN = 100   # sessions.nickname 열 길이

# 프론트가 그대로 화면에 보여 주는 문구다. 어르신이 읽으므로 다음에 할 일을 함께 적는다.
_NICKNAME_TAKEN_DETAIL = (
    "이미 쓰고 있는 이름이에요. 이 이름으로 쓰시던 다른 기기가 있다면, 그 기기의 "
    "'프로필' 탭에서 '다른 기기에서도 쓰기'를 눌러 주세요. 쓰시던 기기가 없다면 "
    "연구진에게 알려 주세요."
)


@app.post("/session")
async def create_session(request: SessionRequest, token: str = Security(_session_header)):
    """닉네임에 묶인 세션 토큰을 발급한다.

    발급받은 토큰이 이후 요청의 신원이 된다. 기기가 토큰을 보관하므로 다음
    방문부터는 닉네임을 다시 적지 않아도 된다.

    아직 아무도 쓰지 않는 이름은 이 요청으로 바로 등록된다. 이미 쓰이는 이름은,
    이 기기가 그 이름의 유효한 토큰을 갖고 있을 때만 통과한다. 서버는 새 기기 앞의
    본인과 같은 이름을 적은 다른 사람을 구별할 수 없으므로, 두 번째 기기는
    /session/link 로 만든 연결 코드를 거쳐야 한다."""
    nickname = (request.nickname or "").strip()
    if not nickname:
        raise HTTPException(status_code=400, detail="닉네임이 필요합니다.")
    if len(nickname) > _NICKNAME_MAX_LEN:
        raise HTTPException(status_code=400, detail="닉네임이 너무 길어요.")

    store = get_store()
    # 이 기기가 이미 이 이름의 세션을 갖고 있으면 그 토큰을 그대로 돌려준다. 방문할
    # 때마다 새 토큰을 찍어 내면 같은 사람의 토큰이 끝없이 쌓인다.
    if token and await store.resolve_session(token) == nickname:
        return {"token": token, "nickname": nickname}

    new_token, status = await store.claim_session(nickname)
    if status == "taken":
        raise HTTPException(status_code=409, detail=_NICKNAME_TAKEN_DETAIL)
    if not new_token:
        raise HTTPException(status_code=503, detail="세션을 발급할 수 없습니다.")
    logger.info(f"🔑 세션 발급 | nickname={nickname}")
    return {"token": new_token, "nickname": nickname}


@app.post("/session/link")
async def create_link(nickname: str = Depends(require_session)):
    """이 기기를 신원으로 삼아, 다른 기기에서 쓸 10분짜리 일회용 연결 코드를 만든다."""
    store = get_store()
    code, status = await store.create_link_code(nickname)
    if status == "limit":
        raise HTTPException(
            status_code=429,
            detail="연결 링크를 너무 많이 만들었어요. 10분 뒤에 다시 만들어 주세요.")
    if not code:
        raise HTTPException(status_code=503, detail="연결 링크를 만들 수 없습니다.")
    logger.info(f"🔗 기기 연결 코드 발급 | nickname={nickname}")
    return {"code": code, "expires_in": store.LINK_TTL_SECONDS}


@app.post("/session/redeem")
async def redeem_link(request: LinkRedeemRequest):
    """연결 코드를 쓰고 그 이름의 이 기기용 세션을 받는다. 코드는 한 번만 통한다."""
    result = await get_store().redeem_link_code(request.code.strip())
    if not result:
        # 없는 코드·만료·이미 사용을 구별해 알려 주지 않는다. 구별해 주면 코드를 짐작하는
        # 쪽에게 단서가 된다.
        raise HTTPException(
            status_code=400,
            detail="연결 링크가 만료되었거나 이미 사용되었어요. 쓰시던 기기에서 새 링크를 만들어 주세요.")
    token, nickname = result
    logger.info(f"🔗 기기 연결 | nickname={nickname}")
    return {"token": token, "nickname": nickname}


# WebSocket 접속용 일회용 티켓.
#
# 브라우저는 WS 핸드셰이크에 헤더를 붙일 수 없어 신원을 쿼리스트링으로 보낼 수밖에
# 없는데, 액세스 로그는 쿼리스트링을 통째로 남긴다. 세션 토큰을 그대로 실으면
# 로그를 읽을 수 있는 쪽이 그 세션을 그대로 쓸 수 있다. 그래서 30초짜리 단발
# 값을 따로 발급해 그것만 쿼리에 싣는다. 로그에 남더라도 이미 소모되었거나
# 만료된 값이다.
#
# 저장은 메모리로 둔다. 수명이 30초라 재기동 시 잃어도 잃을 것이 없고, 그때는
# 프론트가 티켓을 새로 받아 다시 붙으면 그만이다.
_WS_TICKET_TTL = 30.0
_ws_tickets: dict[str, tuple[str, float]] = {}


def _issue_ws_ticket(nickname: str) -> str:
    import secrets
    now = time.time()
    for k, (_, exp) in list(_ws_tickets.items()):     # 만료분 청소
        if exp <= now:
            _ws_tickets.pop(k, None)
    ticket = secrets.token_urlsafe(24)
    _ws_tickets[ticket] = (nickname, now + _WS_TICKET_TTL)
    return ticket


def _redeem_ws_ticket(ticket: str) -> Optional[str]:
    """티켓을 닉네임으로 바꾸고 즉시 폐기한다(1회용)."""
    entry = _ws_tickets.pop(ticket, None)
    if not entry:
        return None
    nickname, exp = entry
    return nickname if exp > time.time() else None


@app.post("/session/ticket")
async def create_ws_ticket(nickname: str = Depends(require_session)):
    """WebSocket 접속에 쓸 30초짜리 일회용 티켓을 발급한다."""
    return {"ticket": _issue_ws_ticket(nickname), "expires_in": int(_WS_TICKET_TTL)}


@app.get("/profile/me")
async def get_my_profile(nickname: str = Depends(require_session)):
    """자기 프로필 조회 — 토큰이 가리키는 닉네임의 것만 준다."""
    profile = await get_store().get_profile(nickname)
    if not profile:
        raise HTTPException(status_code=404, detail="프로필이 아직 없습니다.")
    return {"profile": profile, "store": "postgresql"}


@app.post("/profile/me")
async def save_my_profile(
    request: PatientProfileRequest,
    nickname: str = Depends(require_session),
):
    """자기 프로필 저장 — 본문의 nickname은 무시하고 토큰의 닉네임을 쓴다."""
    request.nickname = nickname
    return await save_profile(request)


@app.get("/profile/{nickname}")
async def get_profile(nickname: str):
    """
    환자 프로필 조회 (PostgreSQL)
    """
    store = get_store()
    profile = await store.get_profile(nickname)
    
    if not profile:
        raise HTTPException(status_code=404, detail=f"{nickname}님의 프로필을 찾을 수 없습니다.")
    
    return {"profile": profile, "store": "postgresql"}

@app.get("/history/{nickname}")
async def get_conversation_history(
    nickname: str,
    limit: int = 10,
):
    """
    대화 기록 조회
    """
    store = get_store()
    results = store.get_recent_conversations(nickname, limit=limit)
    
    return {
        "nickname": nickname,
        "conversations": results,
    }


@app.delete("/history/{nickname}")
async def delete_conversation_history(nickname: str, _=Depends(require_admin_key)):
    """
    사용자의 대화 기록 삭제
    """
    try:
        store = get_store()
        deleted_count = store.clear_conversation_history(nickname)
        logger.info(f"대화 기록 삭제 | nickname={nickname} | count={deleted_count}")
        return {
            "success": True,
            "nickname": nickname,
            "deleted_count": deleted_count,
            "message": f"{nickname}님의 대화 기록 {deleted_count}개가 삭제되었습니다."
        }
    except Exception as e:
        logger.error(f"대화 기록 삭제 실패 | nickname={nickname} | error={e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents")
async def add_documents(request: DocumentRequest, _=Depends(require_admin_key)):
    """
    헬스케어 문서 추가
    """
    try:
        store = get_store()
        from langchain_core.documents import Document
        docs = [
            Document(
                page_content=doc,
                metadata=request.metadatas[i] if request.metadatas and i < len(request.metadatas) else {}
            )
            for i, doc in enumerate(request.documents)
        ]
        store.vectorstore.add_documents(docs)
        
        return {
            "status": "success",
            "message": f"{len(request.documents)}개 문서가 추가되었습니다."
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"문서 추가 중 오류: {str(e)}")


@app.get("/stats")
async def get_stats():
    """
    시스템 통계 조회
    """
    store = get_store()
    try:
        stats = await store.get_stats()
    except Exception:
        stats = {}
    
    return {
        "database_stats": stats,
        "settings": {
            "embedding_model": settings.EMBEDDING_MODEL,
            "embedding_dimension": settings.EMBEDDING_DIMENSION,
            "llm_model": settings.OLLAMA_MODEL,
            "rag_top_k": settings.RAG_TOP_K
        }
    }


# ==========================================
# 관리자 — 대화 기록 CSV 다운로드 (교수/연구자용)
# ==========================================

# 이 CSV를 받는 쪽은 임상 연구자라 영문 필드명이 그대로 헤더에 나오면 읽기 어렵다.
# 내부 키는 코드가 쓰는 그대로 두고 헤더 행만 한국어로 바꾼다.
_CSV_HEADER_KO = {
    "created_at_kst": "날짜시간", "id": "번호", "nickname": "별명",
    "role": "화자", "content": "내용",
    "user_message": "이용자 발화", "ai_message": "챗봇 응답",
    "intent": "의도", "intent_confidence": "의도 신뢰도", "risk_level": "위험도",
    "detected_symptoms": "감지 증상", "risk_categories": "위험 범주",
    "repeated_question": "반복 질문", "topic_drifted": "주제 이탈",
}


def _rows_to_csv(rows: list[dict], fieldnames: list[str]) -> str:
    """행 목록을 CSV 문자열로 직렬화한다(헤더는 한국어 표기)."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    writer.writerow({f: _CSV_HEADER_KO.get(f, f) for f in fieldnames})
    writer.writerows(rows)
    return buf.getvalue()


@app.post("/admin/link-code")
async def admin_issue_link_code(request: AdminLinkRequest, _=Depends(require_admin_password)):
    """쓰시던 기기를 잃은 참여자를 위해 연구진이 연결 코드를 대신 발급한다.

    이미 쓰이는 이름에만 발급한다. 오타로 새 이름을 만들지 않게 하려는 것이다."""
    nickname = (request.nickname or "").strip()
    store = get_store()
    if not nickname or not await store.nickname_in_use(nickname):
        raise HTTPException(status_code=404, detail="등록된 닉네임이 아닙니다.")
    code, status = await store.create_link_code(nickname)
    if status == "limit":
        raise HTTPException(status_code=429, detail="미사용 코드가 너무 많습니다. 10분 뒤에 다시 시도하세요.")
    if not code:
        raise HTTPException(status_code=503, detail="코드를 만들 수 없습니다.")
    logger.info(f"🔗 관리자 연결 코드 발급 | nickname={nickname}")
    return {"nickname": nickname, "code": code, "expires_in": store.LINK_TTL_SECONDS}


@app.post("/admin/login")
async def admin_login(_=Depends(require_admin_password)):
    """관리자 비밀번호 검증 (프론트 관리자 탭 로그인용)."""
    return {"ok": True}


@app.get("/admin/conversations.csv")
async def download_conversations_csv(
    source: str = "history",
    nickname: Optional[str] = None,
    _=Depends(require_admin_password),
    store=Depends(get_store),
):
    """대화 기록을 CSV로 다운로드 (관리자 전용).

    - source=history : 전체 런타임 대화(chat_history). 타임스탬프·메타데이터 없음.
    - source=logs    : 분석 로그(conversation_logs). KST 타임스탬프 + 인텐트/위험도 등.
    - nickname 지정 시 해당 이용자만 추출.
    """
    if source == "logs":
        rows = await store.fetch_conversation_log_rows(nickname)
        fields = store.CONVERSATION_LOG_FIELDS
        base = "conversation_logs"
    else:
        rows = await store.fetch_chat_history_rows(nickname)
        fields = store.CHAT_HISTORY_FIELDS
        base = "conversations"

    csv_text = _rows_to_csv(rows, fields)
    # 엑셀 한글 호환을 위한 UTF-8 BOM
    content = ("\ufeff" + csv_text).encode("utf-8")

    stamp = get_kst_now().strftime("%Y%m%d_%H%M")
    # 한글 닉네임은 Content-Disposition(latin-1) 인코딩 문제가 있어 ASCII만 파일명에 포함
    suffix = f"_{nickname}" if nickname and nickname.isascii() else ""
    filename = f"{base}{suffix}_{stamp}.csv"
    headers = {"Content-Disposition": f'attachment; filename="{filename}"'}
    logger.info(f"📥 관리자 CSV 다운로드 | source={source} | rows={len(rows)} | nickname={nickname or '전체'}")
    return Response(content=content, media_type="text/csv; charset=utf-8", headers=headers)


@app.get("/admin/conversations.json")
async def view_conversations(
    source: str = "history",
    nickname: Optional[str] = None,
    limit: int = 1000,
    _=Depends(require_admin_password),
    store=Depends(get_store),
):
    """대화 기록을 표(컬럼) 형태로 조회 (관리자 전용 — 웹 미리보기용).

    CSV 다운로드와 동일 데이터를 JSON 테이블로 반환한다.
    - columns: 헤더 목록, rows: 행별 값 배열(컬럼 순서 일치).
    - limit > 0 이면 최근 limit개 행만 반환(total로 전체 개수 안내).
    """
    if source == "logs":
        records = await store.fetch_conversation_log_rows(nickname)
        fields = store.CONVERSATION_LOG_FIELDS
    else:
        records = await store.fetch_chat_history_rows(nickname)
        fields = store.CHAT_HISTORY_FIELDS

    total = len(records)
    if limit and limit > 0:
        records = records[-limit:]  # 최근 N행 (오래된→최신 정렬이므로 뒤쪽이 최신)
    table = [[r.get(f, "") for f in fields] for r in records]
    logger.info(f"👁️ 관리자 표 조회 | source={source} | total={total} | shown={len(table)}")
    return {"source": source, "columns": fields, "rows": table, "total": total, "shown": len(table)}


@app.post("/medication/record")
async def record_medication(
    nickname: str,
    medication_name: str,
    notes: Optional[str] = None
):
    """
    복약 완료 기록
    """
    log = medication_reminder.record_medication_taken(nickname, medication_name, notes)
    
    return {
        "status": "success",
        "message": f"{medication_name} 복용이 기록되었습니다.",
        "log": {
            "medication_name": log.medication_name,
            "taken_time": log.taken_time.isoformat() if log.taken_time else None,
            "was_taken": log.was_taken
        }
    }


@app.get("/routine/{nickname}")
async def get_routine_status(nickname: str):
    """
    루틴 상태 조회
    """
    current = routine_manager.get_current_activity(nickname)
    next_activity = routine_manager.get_next_activity(nickname)
    summary = routine_manager.get_daily_summary(nickname)
    suggestions = routine_manager.get_activity_suggestions(nickname)
    
    return {
        "nickname": nickname,
        "current_activity": {
            "activity": current["item"].activity_type.value if current else None,
            "minutes_remaining": current.get("minutes_remaining") if current else None
        } if current else None,
        "next_activity": {
            "activity": next_activity["item"].activity_type.value if next_activity else None,
            "minutes_until": next_activity.get("minutes_until") if next_activity else None
        } if next_activity else None,
        "daily_summary": summary,
        "suggestions": suggestions
    }


class _NoCacheStaticFiles(StaticFiles):
    """모바일 브라우저가 style.css/app.js를 오래 캐싱해 재배포 후에도 옛 버전이
    보이는 문제(2026-06 관찰: 새 HTML은 받았는데 CSS는 한 버전 전 것이 보임)를
    막기 위해, 매 응답에 no-cache(검증 후 사용)를 강제한다. 활발히 자주 바뀌는
    실험적 프론트라 캐시 효율보다 항상 최신판이 보이는 것이 더 중요하다."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
        return response


# 신규 저지연 프론트(/doctor) 정적 서빙 — same-origin이라 CORS/이중 홉 없음.
# "/chat"은 기존 POST /chat API와 겹쳐서 쓸 수 없어 "/doctor"로 마운트
# (구 브랜드명 "건강박사챗봇"에서 따온 경로다. 브랜드는 "온하루"로 바뀌었으나
#  경로는 그대로 둔다 — 배포된 ngrok 주소와 이용자 북마크가 이 경로를 쓴다).
# 모든 API 라우트 정의 뒤에 마운트
# (경로가 겹치지 않아 순서 자체는 안전하지만, 명시적으로 라우트들과 분리해 둔다).
_web_dir = _Path(__file__).resolve().parent.parent / "web"
if _web_dir.is_dir():
    app.mount("/doctor", _NoCacheStaticFiles(directory=str(_web_dir), html=True), name="doctor")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.DEBUG
    )
