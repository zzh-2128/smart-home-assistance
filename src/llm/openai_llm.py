"""OpenAI 兼容接口适配器 —— 默认使用阿里云 DashScope（qwen3.6-plus）。

通过 ChatOpenAI 调用任何 OpenAI 兼容 API。
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from src.llm.base_llm import BaseLLMAdapter

load_dotenv()


class OpenAILLMAdapter(BaseLLMAdapter):
    """OpenAI 兼容 API 适配器。

    默认使用阿里云 DashScope 的 qwen3.6-plus 模型。
    也可切换为任何 OpenAI 兼容的服务商。

    Usage:
        # 使用默认 qwen3.6-plus (DashScope)
        llm = OpenAILLMAdapter()

        # 自定义配置
        llm = OpenAILLMAdapter(
            model="qwen3.6-plus",
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            api_key="sk-xxx",
            temperature=0.7,
        )

        # 工厂方法
        llm = BaseLLMAdapter.create("openai", model="deepseek-chat")
    """

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 OpenAI 兼容适配器。

        Args:
            model: 模型名称，默认读取 DASHSCOPE_MODEL 环境变量，fallback "qwen3.6-plus"
            base_url: API 地址，默认读取 DASHSCOPE_BASE_URL 环境变量
            api_key: API Key，默认读取 DASHSCOPE_API_KEY 环境变量
            temperature: 温度参数 (0-2)，默认读取 LLM_TEMPERATURE 环境变量
            max_tokens: 最大输出 token 数
        """
        super().__init__()
        self._model_name = model or os.getenv("DASHSCOPE_MODEL", "qwen3.6-plus")
        self._base_url = base_url or os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        self._api_key = api_key or os.getenv("DASHSCOPE_API_KEY", "")
        self._temperature = (
            temperature
            if temperature is not None
            else float(os.getenv("LLM_TEMPERATURE", "0.7"))
        )
        self._max_tokens = max_tokens or int(os.getenv("LLM_MAX_TOKENS", "4096"))
        self._extra_kwargs = kwargs

    def _build_model(self) -> BaseChatModel:
        chat_kwargs: dict[str, Any] = {
            "model": self._model_name,
            "api_key": self._api_key,
            "base_url": self._base_url,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        chat_kwargs.update(self._extra_kwargs)
        return ChatOpenAI(**chat_kwargs)

    # ---- 专用属性 ----

    @property
    def base_url(self) -> str:
        """API 端点地址。"""
        return self._base_url
