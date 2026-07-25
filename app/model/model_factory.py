"""
LLM 팩토리 패턴 구현
"""

from typing import Optional, Protocol
from abc import ABC, abstractmethod

from app.config import settings


class LLMInterface(Protocol):
    """LLM 인터페이스 프로토콜"""
    
    async def generate(self, prompt: str, **kwargs) -> str:
        """텍스트 생성"""
        ...
    
    async def chat(self, messages: list[dict], **kwargs) -> str:
        """채팅 형식 생성"""
        ...


class BaseLLM(ABC):
    """LLM 기본 추상 클래스"""
    
    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """텍스트 생성"""
        pass
    
    @abstractmethod
    async def chat(self, messages: list[dict], **kwargs) -> str:
        """채팅 형식 생성"""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """모델 사용 가능 여부"""
        pass


class ModelFactory:
    """LLM 모델 팩토리"""
    
    _instance: Optional[BaseLLM] = None
    _text_instance: Optional[BaseLLM] = None

    @classmethod
    def get_model(cls, force_type: Optional[str] = None) -> BaseLLM:
        """
        LLM 모델 인스턴스 반환
        
        Args:
            force_type: 강제할 모델 타입 ('local', 'openai')
        
        Returns:
            LLM 모델 인스턴스
        """
        if cls._instance is not None and force_type is None:
            return cls._instance
        
        if force_type == "openai" or (force_type is None and settings.OPENAI_API_KEY):
            from .openai_model import OpenAIModel
            try:
                model = OpenAIModel()
                if model.is_available():
                    cls._instance = model
                    return model
            except Exception:
                pass
        
        # 기본값: 로컬 모델 (Ollama)
        from .local_model import LocalLLM
        model = LocalLLM()
        cls._instance = model
        return model
    
    @classmethod
    def get_text_model(cls) -> BaseLLM:
        """
        텍스트(키보드 입력) 턴 전용 모델 인스턴스 반환.

        OLLAMA_MODEL_TEXT가 비어 있으면 기본 모델을 그대로 돌려주므로 설정을
        건드리지 않는 한 기존 동작과 완전히 같다. OpenAI 폴백이 켜져 있을 때도
        분기하지 않는다 — OLLAMA_MODEL_TEXT는 Ollama 모델명이라 의미가 없다.
        """
        if not settings.OLLAMA_MODEL_TEXT or settings.OPENAI_API_KEY:
            return cls.get_model()

        if cls._text_instance is None:
            from .local_model import LocalLLM
            cls._text_instance = LocalLLM(model=settings.OLLAMA_MODEL_TEXT)
        return cls._text_instance

    @classmethod
    def reset(cls):
        """팩토리 인스턴스 초기화"""
        cls._instance = None
        cls._text_instance = None


def get_llm(is_voice: bool = True) -> BaseLLM:
    """
    LLM 인스턴스 가져오기 (편의 함수)

    is_voice 기본값이 True라 기존 호출부는 동작이 바뀌지 않는다. 텍스트 턴을
    처리하는 호출부만 is_voice=False를 넘겨 텍스트 전용 모델을 받는다.
    """
    return ModelFactory.get_model() if is_voice else ModelFactory.get_text_model()
