"""记忆 + Agent 集成 —— 带 SQLite 持久化的对话调用。

对话存储策略：
- 最近 2 轮对话（4 条消息）保留原文存入数据库
- 超过 2 轮的更早对话由 LLM 压缩为摘要存入数据库
- 每次调用前从 DB 加载摘要 + 最近消息作为上下文
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.agent.agent import SYSTEM_PROMPT, agent, llm
from src.memory.chat_memory import ChatMemory

SYSTEM_PROMPT_WITH_SUMMARY = SYSTEM_PROMPT + """

## 之前的对话摘要
{summary}
"""


def get_chat_memory(session_id: str) -> ChatMemory:
    """获取指定会话的记忆管理器。"""
    return ChatMemory(session_id=session_id)


def invoke_with_memory(input_text: str, session_id: str) -> str:
    """带记忆的 Agent 调用。

    流程：
    1. 从 SQLite 加载历史 → 分离摘要和最近消息
    2. 构建上下文消息（摘要注入 system prompt + 最近消息 + 新用户输入）
    3. 调用 Agent
    4. 保存本轮对话到 SQLite
    5. 压缩：超过 2 轮的消息生成摘要存入 DB
    """
    memory = get_chat_memory(session_id)

    # 1. 构建上下文：摘要 + 最近消息
    ctx = memory.build_summary_context(llm=llm, max_recent=4)

    # 2. 组装消息列表
    messages: list = []
    if ctx["summary"]:
        messages.append(SystemMessage(content=SYSTEM_PROMPT_WITH_SUMMARY.format(summary=ctx["summary"])))
    messages.extend(ctx["recent_messages"])
    messages.append(HumanMessage(content=input_text))

    # 3. 调用 Agent
    result = agent.invoke({"messages": messages})

    # 4. 提取 AI 回复
    result_messages = result.get("messages", [])
    ai_response = ""
    for msg in reversed(result_messages):
        if hasattr(msg, "content") and msg.type not in ("human", "system", "tool"):
            ai_response = msg.content
            break

    # 5. 保存本轮对话
    memory.add_user_message(input_text)
    memory.add_ai_message(ai_response)

    # 6. 压缩历史
    memory.compact(llm=llm, keep_recent=4)

    return ai_response


def chat(input_text: str, session_id: str) -> str:
    """invoke_with_memory 的快捷别名。"""
    return invoke_with_memory(input_text, session_id)
