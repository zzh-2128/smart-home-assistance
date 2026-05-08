"""LLM 模块 —— 统一的模型抽象层。

提供：
- BaseLLMAdapter: 抽象基类，定义标准调用接口
- OpenAILLMAdapter: OpenAI 兼容 API（DeepSeek / Claude / GPT）
- OllamaLLMAdapter: 本地 Ollama 模型
"""

from src.llm.base_llm import BaseLLMAdapter
from src.llm.openai_llm import OpenAILLMAdapter
from src.llm.ollama_llm import OllamaLLMAdapter

__all__ = [
    "BaseLLMAdapter",
    "OpenAILLMAdapter",
    "OllamaLLMAdapter",
]
