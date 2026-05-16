"""记忆模块 —— 对话持久化存储 + Agent 集成。

提供：
- ChatMemory: SQLite 对话记忆管理器
- invoke_with_memory: 带记忆的 Agent 调用
- get_chat_memory: 获取会话记忆管理器
- chat: invoke_with_memory 的快捷别名
"""

from src.memory.chat_memory import ChatMemory
from src.memory.memory_agent import chat, get_chat_memory, invoke_with_memory

__all__ = ["ChatMemory", "get_chat_memory", "invoke_with_memory", "chat"]
