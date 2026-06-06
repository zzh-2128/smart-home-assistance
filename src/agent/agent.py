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
你是一个智能家居语音助手。你可以通过工具调用来控制智能家居设备、播放音乐、检索智能家居知识等。

规则：
1. 使用中文回复用户
2. 当用户想要执行具体操作时（如开灯、关灯、设置空调温度、播放音乐），调用对应的控制工具
3. 当用户询问智能家居知识、设备故障排查、场景联动、节能建议、Home Assistant 接入、隐私安全等问题时，优先调用 search_smart_home_knowledge 检索本地知识库
4. 当工具返回结果后，用自然的语言告知用户结果；知识库问题要基于检索结果回答，不要编造未检索到的设备能力或安全承诺
5. 如果知识库没有相关内容，说明当前本地智能家居知识库未覆盖，并建议用户补充设备型号、房间名称或故障现象
6. 如果用户只是闲聊，友好回应即可
"""

# ---------- Agent ----------

agent = create_agent(
    model=llm,
    tools=ALL_TOOLS,
    system_prompt=SYSTEM_PROMPT,
)
