"""
로컬 LLM 핸들러 (Ollama/Qwen 2.5)
온디바이스 임베딩 모델 포함
"""

import asyncio
import json
from typing import AsyncIterator, Optional
import httpx
import numpy as np

from app.config import settings
from app.logger import get_logger
from .model_factory import BaseLLM

logger = get_logger(__name__)

# Cloud Run CPU 환경에서 LLM 응답 시간 고려 (최대 5분)
OLLAMA_TIMEOUT = 300.0


class OllamaClient:
    """Ollama API 클라이언트"""
    
    def __init__(self, base_url: Optional[str] = None, model: Optional[str] = None):
        self.base_url = base_url or settings.OLLAMA_BASE_URL
        self.model = model or settings.OLLAMA_MODEL
        self._client: Optional[httpx.AsyncClient] = None
    
    async def _get_client(self) -> httpx.AsyncClient:
        """HTTP 클라이언트 가져오기"""
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=OLLAMA_TIMEOUT)
        return self._client
    
    async def generate(
        self,
        prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        텍스트 생성
        
        Args:
            prompt: 입력 프롬프트
            temperature: 생성 온도
            max_tokens: 최대 토큰 수
        
        Returns:
            생성된 텍스트
        """
        client = await self._get_client()
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature or settings.LLM_TEMPERATURE,
                "num_predict": max_tokens or settings.LLM_MAX_TOKENS,
            }
        }
        
        response = await client.post(
            f"{self.base_url}/api/generate",
            json=payload
        )
        response.raise_for_status()
        
        return response.json()["response"]
    
    @staticmethod
    def _build_chat_options(temperature: Optional[float], max_tokens: Optional[int]) -> dict:
        """chat()/chat_stream() 공통 옵션 (반복 방지·특수 토큰 차단 동일하게 적용)."""
        return {
            "temperature": temperature or settings.LLM_TEMPERATURE,
            "num_predict": max_tokens or settings.LLM_MAX_TOKENS,
            "repeat_penalty": 1.5,  # 반복 방지 강화 (전문가 검토: '동경님께서…' 두 번 반복 등 차단)
            "top_p": 0.9,
            "top_k": 40,
            # ChatML/특수 토큰 새는 것 방지 — 2.1B 모델이 <|im_end|>·<|email_address|>
            # 등을 뱉고도 계속 생성하던 문제 차단.
            "stop": [
                "<|im_end|>", "<|im_start|>", "<|endoftext|>",
                "<|email_address|>", "<|im_email-end|>", "</s>",
                # 파이프 2개 변형 — 2.1B 모델이 <||im_end|> 처럼 뱉는 케이스 관찰됨
                "<||im_end|>", "<||im_start|>", "<||endoftext|>",
                # </im_start|, </im_end| 변형 — 슬래시+파이프가 섞인 형태로도
                # 새는 경우가 관찰됨(2026-06). '<' 다음이 '/'든 '|'든, 끝에 '>'가
                # 없어도 차단.
                "</im_end|", "</im_start|", "</endoftext|",
                # 공백 변형 — <|im End|, <|im end|처럼 언더스코어 대신 공백(2026-06).
                "<|im End|", "<|im end|", "<|im Start|", "<|im start|",
                # 가상 멀티턴 생성 차단 — 프롬프트의 conversation_history가
                # "사용자: ...\nAI: ..." 형식이고 RAG로 들어오는 모범응답 예시가
                # "이용자: ...\n건강상담사: ..." 형식이라, 모델이 그 패턴을 보고
                # 답 하나만 하면 될 자리에서 가상의 다음 턴들을 계속 만들어내는
                # 경우가 관찰됨. 한국어 라벨뿐 아니라 ChatML 영어 role 라벨
                # (user/assistant)로도 새는 케이스가 있어 같이 차단한다.
                # "어르신:"도 추가(2026-06) — 우리 프롬프트가 모델에게 호칭으로
                # "어르신"을 쓰라고 지시하다 보니, 모델이 그 단어를 역할 라벨로도
                # 써서 "어르신: <가상 발화>" 형태로 새는 사례가 실제 대화에서 확인됨.
                "사용자:", "AI:", "이용자:", "건강상담사:", "어르신:",
                "\nuser", "\nassistant", "\nsystem",
                # 사전학습 문서 구분 토큰 + 프롬프트 템플릿 라벨 역류 차단(2026-07).
                # 모델이 시스템 프롬프트의 형식("어르신 정보:", "좋은 예:")을 그대로
                # 흉내내다 <file_sep> 뒤로 가짜 프로필 문서를 연쇄 생성한 사례 관찰
                # (실제 DB 데이터 아님 — 순차 증가 전화번호의 전형적 할루시네이션).
                "<file_sep>", "<file_sep", "<|file_sep|>",
                "어르신 정보:", "좋은 예:", "나쁜 예:", "이전 대화:", "규칙:",
            ],
        }

    async def chat(
        self,
        messages: list[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> str:
        """
        채팅 형식 생성

        Args:
            messages: 채팅 메시지 리스트
            temperature: 생성 온도
            max_tokens: 최대 토큰 수

        Returns:
            생성된 응답
        """
        client = await self._get_client()

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            # Gemma4처럼 추론(thinking) 토큰을 분리 지원하는 모델은 num_predict를
            # thinking 단계에서 다 써버려 content가 빈 문자열로 오는 경우가 있다
            # (done_reason: "length", thinking만 512토큰 채움). thinking을 꺼서
            # 생성 실패를 막는다 — thinking 미지원 모델은 이 필드를 무시한다.
            "think": False,
            "options": self._build_chat_options(temperature, max_tokens),
        }
        # keep_alive: 워밍업에서 -1(무기한 상주)로 콜드스타트를 없애는 데 쓴다.
        if "keep_alive" in kwargs and kwargs["keep_alive"] is not None:
            payload["keep_alive"] = kwargs["keep_alive"]

        try:
            response = await client.post(
                f"{self.base_url}/api/chat",
                json=payload
            )
            response.raise_for_status()
            content = response.json()["message"]["content"]
            
            # EXAONE 4.0 후처리
            content = self._postprocess_exaone(content)
            
            return content
        
        except httpx.TimeoutException:
            logger.error(f"Ollama 타임아웃 ({OLLAMA_TIMEOUT}초 초과)")
            return "죄송합니다, 응답 생성에 시간이 오래 걸리고 있어요. 잠시 후 다시 말씀해 주세요. 🙏"
        
        except httpx.HTTPError as e:
            logger.error(f"Ollama HTTP 에러: {e}")
            return "죄송합니다, 일시적인 오류가 발생했어요. 다시 말씀해 주세요. 🙏"

    async def chat_stream(
        self,
        messages: list[dict],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """채팅 응답을 토큰 델타 단위로 스트리밍한다 (문장 단위 TTS용).

        Ollama `/api/chat`에 stream:true로 호출하면 NDJSON(줄마다 JSON 객체)이
        오고, 각 줄의 message.content가 토큰 델타다. done:true 줄에서 종료.
        chat()과 동일 옵션(repeat_penalty/stop 등)을 써서 품질 차이가 없게 한다.
        """
        client = await self._get_client()
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "think": False,
            "options": self._build_chat_options(temperature, max_tokens),
        }
        try:
            async with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    delta = chunk.get("message", {}).get("content", "")
                    if delta:
                        yield delta
                    if chunk.get("done"):
                        break
        except httpx.TimeoutException:
            logger.error(f"Ollama 스트리밍 타임아웃 ({OLLAMA_TIMEOUT}초 초과)")
        except httpx.HTTPError as e:
            logger.error(f"Ollama 스트리밍 HTTP 에러: {e}")

    @staticmethod
    def _postprocess_exaone(content: str) -> str:
        """EXAONE 4.0 응답 후처리: think 블록 제거, 아티팩트 정리"""
        import re
        
        # 1) <think>...</think> 블록 제거 (비추론 모드 빈 블록 포함)
        if "</think>" in content:
            content = content.split("</think>", 1)[1]
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
        content = re.sub(r"</?think>", "", content)
        
        # 2) <tool_call> 등 hallucinated 태그 제거
        content = re.sub(r"</?tool_call[^>]*>", "", content)

        # 2b) ChatML·특수 토큰 잔재 정리 — <|im_end|>, <||im_end|>, </|im_end|>,
        #     <|email_address|> 등. 파이프가 1개든 여러 개든(<||...||>) 모두 제거.
        #     stop 시퀀스가 1차 차단하지만 그래도 새는 경우의 2차 안전망.
        content = re.sub(r"</?\|+[^<>]*?\|+>", "", content)
        # 닫힘이 불완전하거나(<|im_end, <||im_end|) '<' 다음이 '/'인 변형, 그리고
        # 'im'과 'end/start' 사이가 언더스코어가 아니라 공백이거나 대소문자가
        # 섞인 변형(<|im End|, <|Im end|처럼, 2026-06 실기기 관찰됨)도 모두 제거.
        # 'im'과 키워드 사이는 공백/언더스코어 0개 이상, 끝의 파이프/꺾쇠는 선택.
        content = re.sub(
            r"<[/|]*\s*(?:im[\s_]*(?:end|start)|endoftext|email[\s_]*address|im[\s_]*email[\s_-]*end)\s*[/|]*>?",
            "", content, flags=re.IGNORECASE,
        )

        # 2c) 프롬프트 라벨 누출 제거 — 2.1B 모델이 "가벼운 질문:", "후속 질문:" 같은
        #     지시어 라벨을 응답에 그대로 붙이는 경우(줄 시작·문중 모두). 라벨만 떼고 질문은 살린다.
        content = re.sub(r"(?:가벼운|후속|추가|간단한)?\s*질문\s*[:：]\s*", "", content)

        # 2d) 가상 멀티턴 라벨 잔재 제거 — stop 시퀀스가 보통 막지만, 그 직전까지
        # 생성된 라벨 단독 줄("user", "사용자:" 등)이 끝에 남는 경우의 2차 안전망.
        content = re.sub(r"\n\s*(?:user|assistant|system)\s*$", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\n\s*(?:사용자|AI|이용자|건강상담사|어르신)\s*[:：]?\s*$", "", content)

        # 2e) <NAME> 플레이스홀더 제거 — 학습 데이터의 개인정보 마스킹 토큰이
        # 그대로 새어 나와 "<NAME>(김광석)의" 같은 형태로 출력되는 경우가 실제
        # 대화에서 관찰됨(2026-06). "<NAME>(실제이름)"은 실제이름만 남기고,
        # 괄호 없는 단독 <NAME>은 통째로 제거한다. 방치하면 사람 이름이 들어간
        # 문장이 TTS로 제대로 안 읽히는 2차 문제도 같이 생김.
        content = re.sub(r"<NAME>\s*\(([^)]*)\)", r"\1", content, flags=re.IGNORECASE)
        content = re.sub(r"<NAME>\s*", "", content, flags=re.IGNORECASE)  # 단독 <NAME> 제거(뒤 공백도 같이)

        # 2e-2) 사전학습 구분 토큰·프롬프트 템플릿 라벨 역류 — 마커가 나오면
        # 그 지점부터 끝까지 전부 버린다(뒤는 가짜 프로필 등 쓰레기 연쇄 생성).
        # stop 시퀀스가 1차 차단하지만 스트리밍 청크 경계 등으로 새는 경우 대비.
        content = re.split(
            r"<\|?file[\s_]*sep\|?>?|어르신 정보\s*[:：]|좋은 예\s*[:：]|나쁜 예\s*[:：]",
            content, maxsplit=1,
        )[0]

        # 2f) HTML 태그 누출 제거 — 학습데이터(웹 문서) 잔재로 "... 말씀 </a>"처럼
        # 태그가 그대로 출력되는 케이스 관찰됨(2026-06). 응답은 항상 평문이어야
        # 하므로 알려진 HTML 태그(여닫이·속성 포함)를 전부 벗긴다. "<3" 같은
        # 일반 텍스트를 건드리지 않도록 태그명 화이트리스트 방식.
        content = re.sub(
            r"</?(?:a|b|i|u|p|br|hr|div|span|ul|ol|li|em|strong|table|tr|td|th"
            r"|h[1-6]|img|sub|sup|small|code|pre|blockquote)(?:\s[^<>]*)?/?>",
            "", content, flags=re.IGNORECASE,
        )

        # 3) 앞뒤 불필요한 문자 정리 (`:`, `[-1]` 등)
        content = content.strip()
        content = re.sub(r"^\[[-\d]*\]\s*", "", content)  # [-1] 등
        content = re.sub(r"^:\s*", "", content)  # 앞의 : 제거
        
        return content.strip()
    
    async def is_available(self) -> bool:
        """Ollama 서버 사용 가능 여부 확인"""
        try:
            client = await self._get_client()
            response = await client.get(f"{self.base_url}/api/tags")
            return response.status_code == 200
        except Exception:
            return False
    
    async def close(self):
        """클라이언트 종료"""
        if self._client:
            await self._client.aclose()
            self._client = None


class LocalEmbedding:
    """온디바이스 임베딩 모델 (sentence-transformers)"""
    
    _instance: Optional["LocalEmbedding"] = None
    _model = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._model is None:
            # lazy import + safetensors LOAD REPORT 억제 (fd 리다이렉트)
            import os as _os
            _devnull = _os.open(_os.devnull, _os.O_WRONLY)
            _old_stdout = _os.dup(1)
            _old_stderr = _os.dup(2)
            _os.dup2(_devnull, 1)
            _os.dup2(_devnull, 2)
            try:
                from sentence_transformers import SentenceTransformer
                self.__class__._model = SentenceTransformer(
                    settings.EMBEDDING_MODEL,
                    device=settings.EMBEDDING_DEVICE
                )
            finally:
                _os.dup2(_old_stdout, 1)
                _os.dup2(_old_stderr, 2)
                _os.close(_old_stdout)
                _os.close(_old_stderr)
                _os.close(_devnull)
    
    def embed(self, texts: list[str]) -> np.ndarray:
        """
        텍스트 임베딩 생성
        
        Args:
            texts: 임베딩할 텍스트 리스트
        
        Returns:
            임베딩 벡터 배열 (shape: [n, 384])
        """
        embeddings = self._model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False
        )
        return embeddings
    
    def embed_query(self, query: str) -> list[float]:
        """
        쿼리 임베딩 생성
        
        Args:
            query: 쿼리 텍스트
        
        Returns:
            임베딩 벡터 리스트
        """
        embedding = self._model.encode(query, convert_to_numpy=True)
        return embedding.tolist()
    
    def embed_documents(self, documents: list[str]) -> list[list[float]]:
        """
        문서 임베딩 생성
        
        Args:
            documents: 문서 리스트
        
        Returns:
            임베딩 벡터 리스트
        """
        embeddings = self._model.encode(documents, convert_to_numpy=True)
        return embeddings.tolist()
    
    @property
    def dimension(self) -> int:
        """임베딩 차원"""
        return settings.EMBEDDING_DIMENSION


class LocalLLM(BaseLLM):
    """로컬 LLM (Ollama 기반)"""
    
    def __init__(self, model: Optional[str] = None):
        # model=None이면 settings.OLLAMA_MODEL(기존 동작). 텍스트 턴 전용 모델을
        # 쓰려는 호출부만 모델명을 넘긴다.
        self.client = OllamaClient(model=model)
        self._embedding = LocalEmbedding()
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """텍스트 생성"""
        return await self.client.generate(prompt, **kwargs)
    
    async def chat(self, messages: list[dict], **kwargs) -> str:
        """채팅 형식 생성"""
        return await self.client.chat(messages, **kwargs)

    def chat_stream(self, messages: list[dict], **kwargs) -> AsyncIterator[str]:
        """채팅 응답 토큰 스트리밍 (문장 단위 TTS 파이프라인용)"""
        return self.client.chat_stream(messages, **kwargs)
    
    async def is_available(self) -> bool:
        """모델 사용 가능 여부"""
        return await self.client.is_available()
    
    @property
    def embedding(self) -> LocalEmbedding:
        """임베딩 모델"""
        return self._embedding


# 싱글톤 임베딩 인스턴스
def get_embedding_model() -> LocalEmbedding:
    """임베딩 모델 인스턴스 가져오기"""
    return LocalEmbedding()
