"""LLM 抽象基类 —— 定义统一的模型调用接口。

所有 LLM 实现（OpenAI、Ollama 等）必须继承此类，
确保上层 Agent 无需关心底层模型差异。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from typing import Any, Protocol, runtime_checkable

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool


@runtime_checkable
class LLMProvider(Protocol):
    """LLM 实例协议 —— 任何合法的 LangChain 聊天模型都满足此协议。"""

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any: ...

    def stream(self, messages: list[BaseMessage], **kwargs: Any) -> Iterator[Any]: ...

    async def ainvoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any: ...

    async def astream(self, messages: list[BaseMessage], **kwargs: Any) -> AsyncIterator[Any]: ...

    def bind_tools(self, tools: list[BaseTool], **kwargs: Any) -> LLMProvider: ...


class BaseLLMAdapter(ABC):
    """LLM 适配器抽象基类。

    封装 LangChain ChatModel，提供统一接口：
    - 同步/异步调用
    - 流式/非流式输出
    - 工具绑定
    - 模型信息查询

    Usage:
        class MyLLM(BaseLLMAdapter):
            def _build_model(self) -> BaseChatModel:
                return ChatOpenAI(model="deepseek-chat", ...)
    """

    def __init__(self) -> None:
        self._model: BaseChatModel | None = None
        self._bound_model: LLMProvider | None = None

    # ---- 子类必须实现 ----

    @abstractmethod
    def _build_model(self) -> BaseChatModel:
        """构建底层 LangChain ChatModel 实例。

        子类在此方法中完成 API Key、base_url、temperature 等配置。
        """

    # ---- 公开属性 ----

    @property
    def model(self) -> BaseChatModel:
        """懒加载获取底层 ChatModel。"""
        if self._model is None:
            self._model = self._build_model()
        return self._model

    @property
    def model_name(self) -> str:
        """模型名称（不触发模型构建）。"""
        return self._model_name if hasattr(self, "_model_name") else "unknown"

    @property
    def temperature(self) -> float:
        """当前温度参数。"""
        return getattr(self.model, "temperature", 0.0)

    # ---- 同步接口 ----

    def invoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any:
        """同步调用 LLM，返回完整结果。"""
        return self.model.invoke(messages, **kwargs)

    def stream(self, messages: list[BaseMessage], **kwargs: Any) -> Iterator[Any]:
        """同步流式调用 LLM，逐步返回 token。"""
        return self.model.stream(messages, **kwargs)

    # ---- 异步接口 ----

    async def ainvoke(self, messages: list[BaseMessage], **kwargs: Any) -> Any:
        """异步调用 LLM，返回完整结果。"""
        return await self.model.ainvoke(messages, **kwargs)

    async def astream(self, messages: list[BaseMessage], **kwargs: Any) -> AsyncIterator[Any]:
        """异步流式调用 LLM，逐步返回 token。"""
        async for chunk in self.model.astream(messages, **kwargs):
            yield chunk

    # ---- 工具绑定 ----

    def bind_tools(self, tools: list[BaseTool], **kwargs: Any) -> LLMProvider:
        """绑定工具列表，返回可调用 LLM 实例。

        绑定后的模型可直接传给 LangGraph create_react_agent。
        """
        self._bound_model = self.model.bind_tools(tools, **kwargs)
        return self._bound_model

    def get_bound_model(self) -> LLMProvider:
        """获取已绑定工具的模型实例。"""
        if self._bound_model is None:
            return self.model
        return self._bound_model

    # ---- 工厂方法 ----

    @classmethod
    def create(cls, provider: str = "openai", **kwargs: Any) -> BaseLLMAdapter:
        """工厂方法：根据 provider 名称创建对应的适配器。

        Args:
            provider: "openai" | "ollama"
            **kwargs: 传递给具体适配器的参数

        Returns:
            BaseLLMAdapter 实例
        """
        if provider == "openai":
            from src.llm.openai_llm import OpenAILLMAdapter

            return OpenAILLMAdapter(**kwargs)
        if provider == "ollama":
            from src.llm.ollama_llm import OllamaLLMAdapter

            return OllamaLLMAdapter(**kwargs)
        msg = f"不支持的 LLM provider: {pOrovider}，可用选项: openai, ollama"
        raise ValueError(msg)
