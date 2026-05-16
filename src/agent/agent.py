"""智能家居助手 Agent —— 纯 Agent 定义。

由 langgraph.json 加载: ./src/agent/agent.py:agent
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from src.tools import ALL_TOOLS

load_dotenv()

# ---------- LLM ----------

llm = ChatOpenAI(
    model=os.getenv("DASHSCOPE_MODEL", "qwen3.6-plus"),
    api_key=os.getenv("DASHSCOPE_API_KEY", ""),
    base_url=os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    temperature=float(os.getenv("LLM_TEMPERATURE", "0.7")),
)

SYSTEM_PROMPT = """\
你是一个智能家居语音助手。你可以通过工具调用来控制智能家居设备、播放音乐等。

规则：
1. 使用中文回复用户
2. 当用户想要执行操作时（如开灯、播放音乐），调用对应的工具
3. 当工具返回结果后，用自然的语言告知用户结果
4. 如果用户只是闲聊，友好回应即可
"""

# ---------- Agent ----------

agent = create_agent(
    model=llm,
    tools=ALL_TOOLS,
    system_prompt=SYSTEM_PROMPT,
)
