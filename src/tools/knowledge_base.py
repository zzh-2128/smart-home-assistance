"""知识库向量检索工具 —— 基于智谱 Embedding-2 + 余弦相似度。

不依赖 LangChain 任何模块，直接调用 ZhipuAI SDK。
"""

from __future__ import annotations

import os

import numpy as np
from dotenv import load_dotenv
from langchain_core.tools import tool
from zhipuai import ZhipuAI

load_dotenv()

# ---- 初始化 ----

_client = ZhipuAI(api_key=os.getenv("STT_API_KEY", ""))
EMBEDDING_MODEL = "embedding-2"


def _embed(texts: list[str]) -> list[list[float]]:
    """将文本列表转为向量。"""
    resp = _client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    # 按 input 顺序返回
    data = sorted(resp.data, key=lambda x: x.index)
    return [d.embedding for d in data]


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """余弦相似度。"""
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


# ---- 知识库 ----

class KnowledgeBase:
    """向量知识库：存储文本 → 计算 embedding → 相似度检索。"""

    def __init__(self) -> None:
        self._docs: list[str] = []
        self._embeddings: list[list[float]] | None = None

    def add_documents(self, docs: list[str]) -> None:
        """添加文档并计算嵌入向量。"""
        self._docs = docs
        if docs:
            self._embeddings = _embed(docs)

    def search(self, query: str, top_k: int = 3) -> list[tuple[str, float]]:
        """检索最相关的 top_k 条文档。

        Returns:
            [(文档内容, 相似度得分), ...]
        """
        if not self._docs or self._embeddings is None:
            return []
        query_vec = _embed([query])[0]
        scores = [_cosine_similarity(query_vec, emb) for emb in self._embeddings]
        ranked = sorted(zip(self._docs, scores), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


# ---- 全局实例 ----

_kb = KnowledgeBase()


def init_knowledge_base(questions: list[str]) -> None:
    """初始化知识库（只计算一次 embedding）。"""
    _kb.add_documents(questions)


# ---- LangChain Tool ----

@tool
def search_faq(query: str) -> str:
    """搜索保险常见问题知识库。当用户询问保险相关问题（如重疾险、医疗险、理赔流程、保费、等待期等）时，调用此工具获取标准答案。

    Args:
        query: 用户的问题，尽量用完整句子
    """
    from src.tools.insurance_faq import FAQ_DATA

    # 懒加载：首次调用时初始化
    if _kb._embeddings is None:
        questions = [item["question"] for item in FAQ_DATA]
        init_knowledge_base(questions)

    results = _kb.search(query, top_k=2)
    if not results:
        return "未找到相关保险知识，请换个方式提问。"

    lines = []
    for question, score in results:
        # 找到对应的回答
        for item in FAQ_DATA:
            if item["question"] == question:
                lines.append(f"[匹配度: {score:.2f}] {item['answer']}")
                break
    return "\n\n".join(lines)


# ---- 测试 ----

if __name__ == "__main__":
    from src.tools.insurance_faq import FAQ_DATA

    questions = [item["question"] for item in FAQ_DATA]
    init_knowledge_base(questions)
    print(f"已加载 {len(questions)} 条FAQ，embedding 维度: {len(_kb._embeddings[0])}")

    for q in ["生病住院能报销吗", "给小孩买保险", "社保够用吗"]:
        print(f"\n[Q] {q}")
        for doc, score in _kb.search(q, top_k=2):
            print(f"  [{score:.3f}] {doc}")
