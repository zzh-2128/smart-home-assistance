"""工具抽象基类 —— 定义 Function Call 工具的标准接口。

所有自定义工具应继承 BaseToolDefinition，
保证统一的 JSON Schema 输出和错误处理。

也可直接使用 LangChain @tool 装饰器（推荐用于简单工具），
此基类更适合需要复杂初始化逻辑的工具（如带 API 连接的）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from langchain_core.tools import BaseTool as LangChainBaseTool
from pydantic import BaseModel, Field


class ToolParameter(BaseModel):
    """工具参数定义。"""

    name: str = Field(description="参数名称")
    type: str = Field(default="string", description="参数类型: string / number / boolean / object / array")
    description: str = Field(default="", description="参数描述")
    required: bool = Field(default=True, description="是否必填")
    default: Any = Field(default=None, description="默认值")
    enum: list[str] | None = Field(default=None, description="可选值列表")


class ToolSchema(BaseModel):
    """工具 JSON Schema 定义。

    符合 OpenAI Function Call 规范。
    """

    name: str = Field(description="工具名称（LLM 据此调用）")
    description: str = Field(description="工具功能描述（LLM 据此判断是否调用）")
    parameters: list[ToolParameter] = Field(default_factory=list, description="参数列表")

    def to_openai_schema(self) -> dict[str, Any]:
        """转换为 OpenAI Function Call 格式。"""
        properties: dict[str, Any] = {}
        required: list[str] = []

        for param in self.parameters:
            prop: dict[str, Any] = {
                "type": param.type,
                "description": param.description,
            }
            if param.enum:
                prop["enum"] = param.enum
            if param.default is not None:
                prop["default"] = param.default
            properties[param.name] = prop
            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }

    def to_langchain_tool(self, func) -> LangChainBaseTool:
        """从函数和 Schema 构建 LangChain Tool。"""
        from langchain_core.tools import StructuredTool

        return StructuredTool(
            name=self.name,
            description=self.description,
            func=func,
            args_schema=self._build_pydantic_model(),
        )

    def _build_pydantic_model(self) -> type[BaseModel]:
        """动态构建 Pydantic 参数模型。"""
        fields: dict[str, Any] = {}
        type_map = {
            "string": str,
            "number": float,
            "integer": int,
            "boolean": bool,
            "object": dict,
            "array": list,
        }

        for param in self.parameters:
            py_type = type_map.get(param.type, str)
            field_kwargs: dict[str, Any] = {"description": param.description}
            if not param.required:
                field_kwargs["default"] = param.default
            fields[param.name] = (py_type, Field(**field_kwargs))

        return type("ToolArgs", (BaseModel,), {"__annotations__": {k: v[0] for k, v in fields.items()}, **{k: v[1] for k, v in fields.items()}})  # type: ignore[misc]


class BaseToolDefinition(ABC):
    """工具定义抽象基类。

    子类只需实现：
    - name: 工具名称
    - description: 工具描述
    - parameters: 参数定义
    - execute: 执行逻辑

    Usage:
        class PlayMusicTool(BaseToolDefinition):
            name = "play_music"
            description = "播放指定歌曲"

            @property
            def parameters(self):
                return [
                    ToolParameter(name="song_name", description="歌曲名称"),
                    ToolParameter(name="artist", description="歌手名", required=False),
                ]

            def execute(self, song_name: str, artist: str = "") -> str:
                return f"正在播放 {artist} 的《{song_name}》"
    """

    # ---- 子类必须定义 ----

    @property
    @abstractmethod
    def name(self) -> str:
        """工具名称。"""

    @property
    @abstractmethod
    def description(self) -> str:
        """工具功能描述。"""

    @property
    def parameters(self) -> list[ToolParameter]:
        """工具参数列表。"""
        return []

    @abstractmethod
    def execute(self, **kwargs: Any) -> str:
        """执行工具逻辑，返回结果字符串。"""

    async def aexecute(self, **kwargs: Any) -> str:
        """异步执行（默认调用同步版本）。"""
        return self.execute(**kwargs)

    # ---- 导出 ----

    def to_schema(self) -> ToolSchema:
        """导出为 ToolSchema。"""
        return ToolSchema(
            name=self.name,
            description=self.description,
            parameters=self.parameters,
        )

    def to_langchain_tool(self) -> LangChainBaseTool:
        """导出为 LangChain Tool 对象。"""
        schema = self.to_schema()
        return schema.to_langchain_tool(self.execute)

    def to_openai_schema(self) -> dict[str, Any]:
        """导出为 OpenAI Function Call JSON Schema。"""
        return self.to_schema().to_openai_schema()

    # ---- 错误处理 ----

    def safe_execute(self, **kwargs: Any) -> str:
        """带错误捕获的安全执行。"""
        try:
            return self.execute(**kwargs)
        except Exception as e:
            return f"工具 [{self.name}] 执行失败: {e}"
