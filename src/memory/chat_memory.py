"""对话记忆模块 —— SQLite 持久化存储。

基于 SQLChatMessageHistory 实现对话历史存储，支持：
- 多会话隔离（按 session_id）
- 长对话自动摘要压缩（最近 2 轮保留原文，更早的压缩为摘要存入 DB）
- 消息增删查

Usage:
    memory = ChatMemory(session_id="user123")
    memory.add_user_message("开灯")
    memory.add_ai_message("灯已打开")
    history = memory.get_messages()
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.chat_message_histories import SQLChatMessageHistory
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

load_dotenv()

DEFAULT_DB_PATH = os.getenv("MEMORY_DB_PATH", "./data/conversation.db")
SUMMARY_PREFIX = "[历史摘要] "


def _ensure_db_dir(db_path: str) -> None:
    parent = Path(db_path).parent
    parent.mkdir(parents=True, exist_ok=True)


class ChatMemory:
    """对话记忆管理器。

    封装 SQLChatMessageHistory，提供便捷的存取接口。
    消息数超过阈值时自动将早期对话压缩为摘要存入数据库，
    最近 2 轮对话保留原始消息。

    Usage:
        memory = ChatMemory("user123")
        memory.add_user_message("今天天气怎么样")
        memory.add_ai_message("今天晴天，适合出门")
        print(memory.get_messages())
    """

    def __init__(
        self,
        session_id: str,
        db_path: str | None = None,
    ) -> None:
        self._session_id = session_id
        self._db_path = db_path or DEFAULT_DB_PATH
        _ensure_db_dir(self._db_path)
        connection = f"sqlite:///{self._db_path}"
        self._history = SQLChatMessageHistory(
            session_id=session_id,
            connection=connection,
        )

    # ---- 属性 ----

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def messages(self) -> list[BaseMessage]:
        return self._history.messages

    @property
    def message_count(self) -> int:
        return len(self._history.messages)

    # ---- 消息操作 ----

    def add_user_message(self, content: str) -> None:
        self._history.add_message(HumanMessage(content=content))

    def add_ai_message(self, content: str) -> None:
        self._history.add_message(AIMessage(content=content))

    def add_message(self, message: BaseMessage) -> None:
        self._history.add_message(message)

    def get_messages(self) -> list[BaseMessage]:
        return self._history.messages

    def get_last_n_messages(self, n: int) -> list[BaseMessage]:
        messages = self._history.messages
        return messages[-n:] if len(messages) > n else messages

    def clear(self) -> None:
        self._history.clear()

    # ---- 摘要与压缩 ----

    def compact(self, llm: Any, keep_recent: int = 4) -> bool:
        """压缩对话历史：保留最近 N 条消息原文，更早的替换为摘要。

        摘要存入数据库时以 AIMessage 存储，内容前缀为 [历史摘要]，
        下次加载时可据此识别。

        Args:
            llm: 用于生成摘要的 LLM 实例
            keep_recent: 保留的最近消息条数（默认 4 = 最近 2 轮对话）

        Returns:
            True 表示执行了压缩，False 表示消息数未达阈值无需压缩
        """
        messages = self._history.messages

        # 过滤掉已有的摘要消息，只统计实际对话
        real_messages = [m for m in messages if not self._is_summary(m)]
        if len(real_messages) <= keep_recent:
            return False

        recent = real_messages[-keep_recent:]
        older = real_messages[:-keep_recent]

        summary_text = self._generate_summary(llm, older)

        # 重建数据库：摘要 + 最近消息
        self._history.clear()
        self._history.add_message(AIMessage(content=f"{SUMMARY_PREFIX}{summary_text}"))
        for msg in recent:
            self._history.add_message(msg)
        return True

    def build_summary_context(
        self,
        llm: Any = None,
        max_recent: int = 4,
    ) -> dict[str, Any]:
        """构建包含摘要和最近消息的上下文（用于调用 Agent 前组装 prompt）。

        如果 DB 中已有压缩后的摘要消息，直接使用。
        如果消息数 > max_recent 但尚未压缩，则实时生成摘要。

        Args:
            llm: LLM 实例（实时摘要时需要）
            max_recent: 保留的最近消息条数

        Returns:
            dict with:
                recent_messages: 最近的消息列表（给 Agent 做 chat_history）
                summary: 摘要文本（None 表示无需摘要）
        """
        messages = self._history.messages

        # 已有摘要消息：直接分离
        if messages and self._is_summary(messages[0]):
            return {
                "recent_messages": messages[1:],
                "summary": messages[0].content[len(SUMMARY_PREFIX):],
            }

        # 消息不多，无需摘要
        if len(messages) <= max_recent:
            return {"recent_messages": messages, "summary": None}

        recent = messages[-max_recent:]
        older = messages[:-max_recent]

        summary = None
        if llm is not None:
            summary = self._generate_summary(llm, older)
        return {"recent_messages": recent, "summary": summary}

    @staticmethod
    def _is_summary(message: BaseMessage) -> bool:
        return isinstance(message, AIMessage) and message.content.startswith(SUMMARY_PREFIX)

    @staticmethod
    def _generate_summary(llm: Any, messages: list[BaseMessage]) -> str:
        from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

        prompt = ChatPromptTemplate.from_messages([
            ("system", "请将以下对话历史压缩为一条包含关键信息的摘要。保留重要事实、用户偏好和决策。"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "请生成对话摘要。"),
        ])
        chain = prompt | llm
        result = chain.invoke({"chat_history": messages})
        return result.content
