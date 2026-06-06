"""工具模块 —— 汇集所有 Function Call 工具。

LLM agent 通过 ALL_TOOLS 列表获取所有可用工具。
新增工具只需：
1. 在此目录创建新文件，按 tool_demo1.py 格式编写
2. 在此处 import 并加入 ALL_TOOLS 列表

提供两种工具编写方式：
- @tool 装饰器（简单工具，推荐）
- BaseToolDefinition 继承（复杂工具，需初始化逻辑时使用）
"""

from src.tools.base_tool import BaseToolDefinition, ToolParameter, ToolSchema
from src.tools.home_control_tool import control_light, get_device_status, set_temperature
from src.tools.knowledge_base import search_faq
from src.tools.music_tool import pause_music, play_music, resume_music
from src.tools.smart_home_rag import search_smart_home_knowledge
from src.tools.tool_demo1 import get_current_time

ALL_TOOLS = [
    get_current_time,
    play_music,
    pause_music,
    resume_music,
    control_light,
    set_temperature,
    get_device_status,
    search_faq,
    search_smart_home_knowledge,
]

__all__ = [
    "ALL_TOOLS",
    "BaseToolDefinition",
    "ToolParameter",
    "ToolSchema",
    "get_current_time",
    "play_music",
    "pause_music",
    "resume_music",
    "control_light",
    "set_temperature",
    "get_device_status",
    "search_faq",
    "search_smart_home_knowledge",
]
