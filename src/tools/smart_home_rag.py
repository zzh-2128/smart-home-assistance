"""智能家居 RAG 检索工具 —— 基于智谱 Embedding + 余弦相似度。

使用环境变量：
- EMBEDDING_API_KEY：智谱 Embedding API Key
- EMBEDDING_MODEL：Embedding 模型，默认 embedding-2
- EMBEDDING_BASE_URL：Embedding 接口，默认智谱 OpenAI 兼容 embeddings 地址
- RAG_MIN_SCORE：最低匹配分数，默认 0.35
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import requests
from dotenv import load_dotenv
from langchain_core.tools import tool

from src.tools.smart_home_qa import SMART_HOME_QA_DATA

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "embedding-2"
DEFAULT_EMBEDDING_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/embeddings"
DEFAULT_MIN_SCORE = 0.35


@dataclass(frozen=True)
class SmartHomeDocument:
    """一条可检索的智能家居知识文档。"""

    question: str
    answer: str
    category: str
    source: str = "smart_home_qa"

    @property
    def text(self) -> str:
        """用于 embedding 和返回给 LLM 的完整文本。"""
        return f"问题：{self.question}\n答案：{self.answer}"


def _get_embedding_model() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)


def _get_embedding_base_url() -> str:
    return os.getenv("EMBEDDING_BASE_URL", DEFAULT_EMBEDDING_BASE_URL)


def _get_min_score() -> float:
    raw_value = os.getenv("RAG_MIN_SCORE", str(DEFAULT_MIN_SCORE))
    try:
        return float(raw_value)
    except ValueError:
        return DEFAULT_MIN_SCORE


def _get_embedding_api_key() -> str:
    """读取 Embedding API Key。"""
    api_key = os.getenv("EMBEDDING_API_KEY", "")
    if not api_key:
        msg = "缺少 EMBEDDING_API_KEY，请在 .env 中配置智谱 Embedding API Key。"
        raise RuntimeError(msg)
    return api_key


def _embed(texts: list[str]) -> list[list[float]]:
    """将文本列表转为向量。

    直接调用智谱 OpenAI 兼容 Embeddings HTTP 接口，避免引入 zhipuai SDK
    与 LangGraph CLI 的依赖解析冲突。
    """
    if not texts:
        return []

    response = requests.post(
        _get_embedding_base_url(),
        headers={
            "Authorization": f"Bearer {_get_embedding_api_key()}",
            "Content-Type": "application/json",
        },
        json={
            "model": _get_embedding_model(),
            "input": texts,
        },
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
    embeddings = [item["embedding"] for item in data]
    if len(embeddings) != len(texts):
        msg = f"Embedding 返回数量异常：期望 {len(texts)}，实际 {len(embeddings)}"
        raise RuntimeError(msg)
    return embeddings


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """计算余弦相似度，零向量返回 0。"""
    a_arr = np.array(a, dtype=float)
    b_arr = np.array(b, dtype=float)
    denominator = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    if denominator == 0:
        return 0.0
    return float(np.dot(a_arr, b_arr) / denominator)


def _build_documents() -> list[SmartHomeDocument]:
    """从内置 QA 数据构建文档。"""
    return [
        SmartHomeDocument(
            question=item["question"],
            answer=item["answer"],
            category=item.get("category", "智能家居"),
        )
        for item in SMART_HOME_QA_DATA
    ]


class SmartHomeKnowledgeBase:
    """智能家居向量知识库。"""

    def __init__(self) -> None:
        self._documents: list[SmartHomeDocument] = []
        self._embeddings: list[list[float]] | None = None

    @property
    def document_count(self) -> int:
        return len(self._documents)

    @property
    def embedding_dimension(self) -> int:
        if not self._embeddings:
            return 0
        return len(self._embeddings[0])

    def ensure_loaded(self) -> None:
        """首次检索时加载内置 QA 并计算 embedding。"""
        if self._embeddings is not None:
            return
        self._documents = _build_documents()
        self._embeddings = _embed([doc.text for doc in self._documents])

    def search(self, query: str, top_k: int = 3, min_score: float | None = None) -> list[tuple[SmartHomeDocument, float]]:
        """检索最相关的智能家居知识。"""
        self.ensure_loaded()
        if not self._documents or self._embeddings is None:
            return []

        threshold = _get_min_score() if min_score is None else min_score
        query_vec = _embed([query])[0]
        scored = [
            (doc, _cosine_similarity(query_vec, embedding))
            for doc, embedding in zip(self._documents, self._embeddings)
        ]
        ranked = sorted(scored, key=lambda item: item[1], reverse=True)
        return [(doc, score) for doc, score in ranked if score >= threshold][:top_k]


_kb = SmartHomeKnowledgeBase()


def search_smart_home_knowledge_raw(query: str, top_k: int = 3, min_score: float | None = None) -> list[tuple[SmartHomeDocument, float]]:
    """供测试和脚本直接调用的原始检索接口。"""
    return _kb.search(query=query, top_k=top_k, min_score=min_score)


@tool
def search_smart_home_knowledge(query: str) -> str:
    """检索智能家居知识库。用户询问设备故障排查、场景联动、灯光/空调/音乐控制建议、Home Assistant 接入、设备离线、隐私安全等知识性问题时调用。"""
    try:
        results = search_smart_home_knowledge_raw(query=query, top_k=3)
    except Exception as exc:
        return f"智能家居知识库检索失败：{exc}"

    if not results:
        return "未找到足够相关的智能家居知识。请补充设备类型、房间名称或故障现象后再试。"

    lines = [f"找到 {len(results)} 条相关智能家居知识："]
    for doc, score in results:
        lines.append(
            "\n".join(
                [
                    "",
                    f"[来源: {doc.source} | 分类: {doc.category} | 匹配度: {score:.2f}]",
                    f"问题：{doc.question}",
                    f"答案：{doc.answer}",
                ]
            )
        )
    return "\n".join(lines)


if __name__ == "__main__":
    queries = [
        "客厅灯打不开怎么办",
        "空调设置多少度比较省电",
        "设备离线怎么处理",
    ]
    print(f"智能家居 QA 条目数: {len(SMART_HOME_QA_DATA)}")
    print(f"Embedding 模型: {_get_embedding_model()}")
    for query in queries:
        print(f"\n[Q] {query}")
        print(search_smart_home_knowledge.invoke({"query": query}))
