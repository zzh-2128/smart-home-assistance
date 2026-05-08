"""Ollama 本地 LLM 适配器 —— 支持本地部署的开源模型。

Ollama 提供 OpenAI 兼容接口，因此继承 OpenAILLMAdapter，
只需调整默认参数即可。
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

from src.llm.base_llm import BaseLLMAdapter

load_dotenv()

# 尝试导入 langchain_ollama，若未安装则降级提示
try:
    from langchain_ollama import ChatOllama

    HAS_OLLAMA = True
except ImportError:  # pragma: no cover
    HAS_OLLAMA = False


class OllamaLLMAdapter(BaseLLMAdapter):
    """Ollama 本地模型适配器。

    需要先安装 Ollama 并拉取模型：
        ollama pull qwen3:latest

    Usage:
        llm = OllamaLLMAdapter(model="qwen3:latest")
        llm = BaseLLMAdapter.create("ollama", model="deepseek-r1:8b")
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 Ollama 适配器。

        Args:
            model: 模型名称，如 "qwen3:latest"、"deepseek-r1:8b"
                   默认读取 OLLAMA_MODEL 环境变量，fallback "qwen3:latest"
            base_url: Ollama 服务地址，默认 http://localhost:11434
            temperature: 温度参数
            num_predict: 最大输出 token 数
        """
        if not HAS_OLLAMA:
            msg = (
                "langchain-ollama 未安装，请运行: pip install langchain-ollama\n"
                "或安装 Ollama: https://ollama.com"
            )
            raise ImportError(msg)

        super().__init__()
        self._model_name = model or os.getenv("OLLAMA_MODEL", "qwen3:latest")
        self._base_url = base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self._temperature = (
            temperature
            if temperature is not None
            else float(os.getenv("OLLAMA_TEMPERATURE", "0.7"))
        )
        self._num_predict = num_predict or int(os.getenv("OLLAMA_NUM_PREDICT", "4096"))
        self._extra_kwargs = kwargs

    def _build_model(self):
        return ChatOllama(
            model=self._model_name,
            base_url=self._base_url,
            temperature=self._temperature,
            num_predict=self._num_predict,
            **self._extra_kwargs,
        )

    @property
    def base_url(self) -> str:
        """Ollama 服务地址。"""
        return self._base_url
