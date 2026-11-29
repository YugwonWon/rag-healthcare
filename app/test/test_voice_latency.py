"""음성 지연 개선(첫 조각 쉼표 분할·GraphRAG 키워드 캐시) 회귀 테스트."""

import asyncio

from app.knowledge_graph.graph_rag import GraphRAGRetriever
from app.voice.streaming_chat import _sentence_stream


def _chunks(text: str, min_chars: int) -> list[str]:
    async def tokens():
        for ch in text:  # 글자 단위로 흘려 실제 스트리밍처럼 경계를 늦게 본다
            yield ch

    async def collect():
        return [c async for c in _sentence_stream(tokens(), min_chars)]

    return asyncio.run(collect())


def test_first_clause_split_at_comma():
    text = "밤에 잠이 안 오시면 많이 힘드시죠, 낮잠을 줄여 보세요. 저녁에는, 따뜻한 물로 씻으세요."
    assert _chunks(text, 10) == [
        "밤에 잠이 안 오시면 많이 힘드시죠,",
        "낮잠을 줄여 보세요.",
        "저녁에는, 따뜻한 물로 씻으세요.",  # 두 번째 문장부터는 쉼표에서 끊지 않는다
    ]


def test_short_clause_and_number_comma_not_split():
    assert _chunks("네, 그러셨군요. 좋아요.", 10) == ["네, 그러셨군요.", "좋아요."]
    assert _chunks("하루 1,000보 정도 걸으시면 좋아요.", 10) == ["하루 1,000보 정도 걸으시면 좋아요."]


def test_disabled_keeps_whole_sentences():
    assert _chunks("밤에 잠이 안 오시면 많이 힘드시죠, 낮잠을 줄여 보세요.", 0) == [
        "밤에 잠이 안 오시면 많이 힘드시죠, 낮잠을 줄여 보세요."
    ]


class _FakeKG:
    def __init__(self):
        self.calls = 0

    def get_symptom_conditions(self, keyword):
        self.calls += 1
        return ["불면증", "우울증"] if keyword == "불면" else []

    def get_condition_info(self, name):
        self.calls += 1
        if name == "불면":  # 증상 노드는 질환 정보가 없다
            return {}
        return {"condition": name, "description": f"{name} 설명", "symptoms": [{"name": "불면"}]}

    def find_related_nodes(self, keyword, depth=2):
        self.calls += 1
        return []


def test_graph_keyword_cache_and_max_parts():
    rag = object.__new__(GraphRAGRetriever)  # Neo4j·임베딩 없이 검색 로직만
    rag.kg = _FakeKG()
    rag._node_names = ["불면"]
    rag._node_embeddings = None
    rag._keyword_cache = {}

    first = rag.search("요즘 불면 때문에 힘들어")
    calls = rag.kg.calls
    assert first.count("▶") == 2
    assert rag.search("불면이 계속돼요") == first
    assert rag.kg.calls == calls  # 같은 키워드는 Neo4j를 다시 부르지 않는다
    assert rag.search("불면이 계속돼요", max_parts=1).count("▶") == 1
