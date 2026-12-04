from __future__ import annotations

from typing import Mapping, Sequence

from contexts.medical_qa.domain.intent.classifier import Classification, IntentClassifier
from contexts.medical_qa.domain.intent.entity_linker import EntityLinker
from contexts.medical_qa.domain.model import (
    Answer,
    DocumentChunk,
    DocumentHit,
    Entity,
    EntityLabel,
    GraphQuery,
    GraphResult,
    Question,
)
from contexts.medical_qa.domain.ports import (
    CachePort,
    EmbeddingPort,
    EntityCatalogPort,
    GraphPort,
    LexicalPort,
    LLMPort,
    VectorPort,
)


class FakeGraph:
    def __init__(self, rows: Sequence[Mapping] = (), columns: Sequence[str] = ()) -> None:
        self.rows = tuple(rows)
        self.columns = tuple(columns)
        self.queries: list[GraphQuery] = []
        self.down = False

    def execute(self, query: GraphQuery) -> GraphResult:
        self.queries.append(query)
        return GraphResult(rows=self.rows, columns=self.columns)

    def healthy(self) -> bool:
        return not self.down


class FakeCatalog:
    def __init__(self, names: Mapping[EntityLabel, tuple[str, ...]] | None = None) -> None:
        self._names = names or {label: () for label in EntityLabel}

    def names(self) -> Mapping[EntityLabel, tuple[str, ...]]:
        return self._names


class FakeEmbedding:
    dimension = 4

    def __init__(self) -> None:
        self.calls: list[Sequence[str]] = []

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.1, 0.2, 0.3, float(len(t) % 7)] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return [0.1, 0.2, 0.3, 0.4]


class FakeVector:
    def __init__(self, hits: Sequence[DocumentHit] = ()) -> None:
        self.hits = list(hits)
        self.stored: list[DocumentChunk] = []

    def search(self, vector: Sequence[float], top_k: int) -> list[DocumentHit]:
        return self.hits[:top_k]

    def upsert(self, chunks: Sequence[DocumentChunk], vectors: Sequence[Sequence[float]]) -> int:
        self.stored.extend(chunks)
        return len(chunks)

    def count(self) -> int:
        return len(self.stored)

    def reset(self) -> None:
        self.stored.clear()


class FakeLexical:
    def __init__(self, hits: Sequence[DocumentHit] = ()) -> None:
        self.hits = list(hits)
        self.documents: list[DocumentChunk] = []

    def search(self, query: str, top_k: int) -> list[DocumentHit]:
        return self.hits[:top_k]

    def build(self, chunks: Sequence[DocumentChunk]) -> int:
        self.documents = list(chunks)
        return len(self.documents)

    def count(self) -> int:
        return len(self.documents)


class FakeLLM:
    def __init__(self, reply: str = "好的", available: bool = True, raises: Exception | None = None):
        self.reply = reply
        self._available = available
        self.raises = raises
        self.prompts: list[tuple[str, str]] = []

    def complete(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        timeout_s: float | None = None,
    ) -> str:
        self.prompts.append((system, user))
        if self.raises:
            raise self.raises
        return self.reply

    @property
    def available(self) -> bool:
        return self._available


class FakeCache:
    def __init__(self) -> None:
        self.data: dict[str, Answer] = {}
        self.ttls: dict[str, int | None] = {}
        self.hits = 0

    def get(self, key: str) -> Answer | None:
        value = self.data.get(key)
        if value is not None:
            self.hits += 1
        return value

    def set(self, key: str, value: Answer, ttl_s: int | None = None) -> None:
        self.data[key] = value
        self.ttls[key] = ttl_s

    def clear(self) -> None:
        self.data.clear()
        self.ttls.clear()


def make_entity(name: str = "高血压", label: EntityLabel = EntityLabel.DISEASE) -> Entity:
    return Entity(name=name, label=label)


def make_hit(text: str = "高血压的常见症状包括头痛头晕。", chunk_id: str = "c1") -> DocumentHit:
    return DocumentHit(
        chunk=DocumentChunk(chunk_id=chunk_id, text=text, source="doc.pdf", page=1, title="doc"),
        score=0.9,
    )


def assert_ports_conform() -> None:
    assert isinstance(FakeGraph(), GraphPort)
    assert isinstance(FakeCatalog(), EntityCatalogPort)
    assert isinstance(FakeEmbedding(), EmbeddingPort)
    assert isinstance(FakeVector(), VectorPort)
    assert isinstance(FakeLexical(), LexicalPort)
    assert isinstance(FakeLLM(), LLMPort)
    assert isinstance(FakeCache(), CachePort)


# --- 意图识别测试用的最小图谱词表（结构与真实库一致）---
CATALOG: dict[EntityLabel, tuple[str, ...]] = {
    EntityLabel.DISEASE: ("高血压", "感冒", "糖尿病", "头痛", "失眠", "咳嗽", "癌", "亚健康"),
    EntityLabel.SYMPTOM: ("咳嗽", "头痛", "乏力", "恶心", "失眠", "发热"),
    EntityLabel.DRUG: ("阿莫西林胶囊", "阿莫西林颗粒", "布洛芬缓释胶囊", "感冒灵颗粒"),
    EntityLabel.FOOD: ("鸡蛋", "芹菜", "小米", "深海鱼", "白酒"),
    EntityLabel.CHECK: ("血常规", "心电图", "肝功能"),
    EntityLabel.DEPARTMENT: ("心内科", "呼吸内科"),
    EntityLabel.PRODUCER: ("华润三九", "哈药集团"),
}

ALIASES = {
    "血压高": "高血压",
    # 症状口语说法（与 dict/entity_aliases.json 保持一致）
    "很累": "乏力",
    "总是累": "乏力",
    "容易累": "乏力",
    "睡不好": "失眠",
    "睡不着": "失眠",
}


def make_linker(aliases: Mapping[str, str] | None = None) -> EntityLinker:
    return EntityLinker(CATALOG, aliases=aliases if aliases is not None else ALIASES)


def make_question(text: str) -> Question:
    return Question(original=text).with_entities(make_linker().link(text))


def classify(text: str) -> tuple[Question, Classification]:
    question = make_question(text)
    return question, IntentClassifier().classify(question)
