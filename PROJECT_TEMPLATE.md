# 智能家居 LLM 助手 —— 工程模板

## 一、项目概述

基于 LLM 的智能家居语音助手，核心流程：

```
用户语音 → 唤醒词检测 → VAD → STT → 意图分类 → LLM(Agent) → Function Call → TTS → 数字人播报
```

Agent 使用 **LangGraph + create_react_agent** 构建，可在 **LangGraph Studio** 中可视化调试。

---

## 二、技术栈总览

| 模块 | 技术方案 | 说明 |
|------|---------|------|
| **Agent 框架** | LangGraph `create_react_agent` | 自动管理工具调用循环，支持 LangGraph Studio 可视化 |
| **LLM** | DeepSeek（OpenAI 兼容接口） | 通过 `langchain-openai` 的 `ChatOpenAI` 调用 |
| **Tools** | LangChain `@tool` 装饰器 | 每个工具一个函数，LLM 自动选择调用 |
| **唤醒词检测** | Porcupine / OpenWakeWord | 端侧持续监听，唤醒后启动 VAD |
| **VAD** | Silero VAD / sherpa-onnx | 端侧实时语音活动检测 |
| **STT** | Whisper | 流式语音转文字 |
| **TTS** | Cartesia / Elevenlabs / Coqui TTS | 情感化语音合成 |
| **数字人** | wavezkip / SadTalker | 音频驱动唇型同步 |
| **对话记忆** | SQLite + 环形缓冲区 | 短期上下文 + 长期持久化 |
| **配置管理** | `.env` + `python-dotenv` | 所有 API Key 集中管理，不留硬编码 |

---

## 三、工程文件结构

```
src/
├── agent/                          # Agent 核心
│   ├── __init__.py                 # 导出 agent 对象
│   └── agent.py                    # 主入口：create_react_agent 构建 agent
│
├── tools/                          # Function Call 工具集
│   ├── __init__.py                 # 汇集所有工具到 ALL_TOOLS 列表
│   ├── tool_demo1.py               # ⭐ 工具编写模板（所有新工具照此格式）
│   ├── music_tool.py               # 音乐播放工具
│   └── home_control_tool.py        # 智能家居控制工具
│
├── audio/                          # 音频处理（待实现）
│   ├── audio_capture.py            # 麦克风流式采集
│   ├── audio_player.py             # 音频播放
│   └── webrtc_processing.py        # 回声消除+降噪
│
├── wake_word/                      # 唤醒词检测（待实现）
│   └── porcupine_wake_word.py
│
├── stt/                            # 语音识别（待实现）
│   ├── base_stt.py
│   └── whisper_stt.py
│
├── intent/                         # 意图分类（待实现）
│   ├── intent_classifier.py
│   └── intent_routes.py
│
├── tts/                            # 语音合成（待实现）
│   ├── base_tts.py
│   └── cartesia_tts.py
│
├── memory/                         # 对话记忆（待实现）
│   ├── conversation_store.py
│   ├── long_term_memory.py
│   └── context_manager.py
│
├── pipeline/                       # 处理管道（待实现）
│   ├── orchestrator.py
│   └── voice_pipeline.py
│
├── api/                            # 外部 API 集成（待实现）
│   ├── base_api.py
│   ├── qq_music_api.py
│   └── home_assistant_api.py
│
├── config/                         # 配置（待创建）
│   ├── __init__.py
│   └── config.py
│
├── server/                         # Web 服务（待实现）
│   ├── app.py
│   └── websocket_server.py
│
└── monitoring/                     # 可观测性（待实现）
    ├── tracing.py
    └── structured_logger.py

langgraph.json                       # LangGraph 配置（Studio 入口）
.env                                 # 环境变量（API Key 等，需用户自行填写）
pyproject.toml                       # Python 项目配置
PROJECT_TEMPLATE.md                  # 本文件：工程模板说明
```

### 关键文件说明

| 文件 | 作用 |
|------|------|
| `src/agent/agent.py` | Agent 主入口，`langgraph.json` 引用此文件中的 `agent` 对象 |
| `src/tools/__init__.py` | 工具注册中心，新增工具需在此加入 `ALL_TOOLS` |
| `src/tools/tool_demo1.py` | 工具编写标准模板，所有新工具严格按此格式 |
| `langgraph.json` | LangGraph Studio 配置，声明 graph 入口和环境变量文件 |
| `.env` | 所有 API Key 存放处，**不提交到 Git** |

---

## 四、Agent 框架说明

### 当前实现

使用 `langgraph.prebuilt.create_react_agent` 创建 agent：

```python
# src/agent/agent.py（核心代码结构）
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent
from src.tools import ALL_TOOLS

llm = ChatOpenAI(
    model="deepseek-chat",
    api_key=os.getenv("LLM_API_KEY"),
    base_url="https://api.deepseek.com/v1",
)

agent = create_react_agent(
    model=llm,
    tools=ALL_TOOLS,
    prompt=SYSTEM_PROMPT,
)
```

### ReAct 循环原理

```
用户输入 → LLM 分析意图 → 需要工具？
                            ├── 是 → 调用对应 Tool → 获取结果 → 返回 LLM 继续思考
                            └── 否 → 生成最终回复 → 返回用户
```

`create_react_agent` 自动管理这个循环，无需手动编写 StateGraph。

### 如何扩展

1. **新增工具**：在 `src/tools/` 下创建文件 → 在 `__init__.py` 注册
2. **切换模型**：修改 `.env` 中的 `LLM_MODEL` / `LLM_BASE_URL`
3. **调整提示词**：修改 `agent.py` 中的 `SYSTEM_PROMPT`

---

## 五、Tools 编写规范

所有工具文件必须按照 `src/tools/tool_demo1.py` 的格式编写。

### 标准格式

```python
"""工具描述 —— 简要说明工具用途。"""

import datetime

from langchain_core.tools import tool


@tool
def tool_function_name(param1: str, param2: str = "") -> str:
    """工具的中文描述，LLM 根据此描述决定是否调用此工具。

    Args:
        param1: 参数1的说明
        param2: 参数2的说明（可选）

    Returns:
        返回给 LLM 的结果描述字符串。
    """
    # TODO: 在这里实现实际的 API 调用逻辑
    return f"操作结果：{param1} 已完成"


# 本地测试
if __name__ == "__main__":
    print(tool_function_name.name)
    print(tool_function_name.description)
    print(tool_function_name.args)
```

### 规范要求

1. **必须使用 `@tool` 装饰器**（从 `langchain_core.tools` 导入）
2. **函数名 = 工具名称**，LLM 通过名称来调用
3. **docstring = 工具描述**，LLM 根据此描述判断是否调用，**必须用中文写清楚功能**
4. **参数必须有类型注解**，帮助 LLM 理解参数含义
5. **返回值建议为字符串**，方便 LLM 理解和整合到回复中
6. **每个文件增加 `if __name__ == "__main__":`** 测试块，方便独立验证

### 注册新工具

写完工具文件后，在 `src/tools/__init__.py` 中注册：

```python
from src.tools.your_new_tool import your_function

ALL_TOOLS = [
    ...原有的工具,
    your_function,  # 加入列表即可
]
```

---

## 六、API Key 配置清单

以下是项目中所有需要用户自行获取的 API Key。**所有 Key 在 `.env` 中默认留空，请逐项获取并填写。**

| 序号 | 服务 | 用途 | 环境变量 | 获取地址 |
|------|------|------|---------|---------|
| 1 | **DeepSeek** | LLM 大模型 | `LLM_API_KEY` | https://platform.deepseek.com/api_keys |
| 2 | **Whisper / Deepgram** | 语音识别 (STT) | `STT_API_KEY` | https://platform.openai.com 或 https://deepgram.com |
| 3 | **Cartesia / ElevenLabs** | 语音合成 (TTS) | `TTS_API_KEY` | https://cartesia.ai 或 https://elevenlabs.io |
| 4 | **Porcupine** | 唤醒词检测 | `WAKE_WORD_ACCESS_KEY` | https://picovoice.ai/platform/porcupine/ |
| 5 | **QQ 音乐 / 网易云音乐** | 音乐播放 | `MUSIC_API_KEY` | 各自的开放平台 |
| 6 | **Home Assistant** | 家居设备控制 | `HOME_ASSISTANT_TOKEN` | 你的 HA 实例 → 个人资料 → 长期访问令牌 |
| 7 | **wavezkip / D-ID** | 数字人渲染 | `DIGITAL_HUMAN_API_KEY` | 对应服务商官网 |

> **注意**：`.env` 文件包含敏感信息，**不要提交到 Git**。已将 `.env` 加入 `.gitignore`。

---

## 七、用户待办清单

拿到模板后，按以下步骤完成项目初始化：

### 第一步：安装依赖

```bash
cd "E:\实验\agent\工程模板 - 副本"
pip install -e ".[dev]"
```

### 第二步：获取 API Key

参照 [第六节 API Key 配置清单](#六api-key-配置清单)，逐一获取并填写到 `.env` 文件中。

**最少需要**：`LLM_API_KEY`（DeepSeek），其余模块可后续逐步接入。

### 第三步：验证 Agent 可运行

```bash
# 测试工具模块
python -m src.tools.tool_demo1

# 测试 agent 导入
python -c "from src.agent import agent; print('Agent loaded:', type(agent).__name__)"
```

### 第四步：启动 LangGraph Studio

```bash
langgraph dev
```

浏览器打开 `http://localhost:8123`，即可看到 agent graph 并进行可视化调试。

### 第五步：后续开发

- **新增工具**：按照 `src/tools/tool_demo1.py` 的格式编写，在 `__init__.py` 注册
- **实现各模块**：按 `src/` 下的目录结构逐个实现（audio / stt / tts / memory / pipeline / api）
- **部署**：完成后用 Docker 部署

---

## 八、LangGraph Studio 使用说明

### 启动

```bash
cd "E:\实验\agent\工程模板 - 副本"
langgraph dev
```

### 配置说明（`langgraph.json`）

```json
{
  "dependencies": ["."],
  "graphs": {
    "agent": "./src/agent/agent.py:agent"
  },
  "env": ".env"
}
```

- `graphs.agent`：指向 `src/agent/agent.py` 中导出的 `agent` 对象
- `env`：自动加载 `.env` 中的环境变量
- `dependencies`：包含当前目录作为包依赖

### 在 Studio 中测试

1. 左侧选择 `agent` graph
2. 在聊天框输入消息（如"现在几点了？"）
3. 观察 ReAct 循环：LLM 思考 → 工具调用 → 结果返回
4. 可在 Graph 视图查看节点执行流程

### 常见问题

- **Graph 加载失败**：检查 `langgraph.json` 路径是否正确，`.env` 是否配置了 `LLM_API_KEY`
- **工具不可见**：检查工具是否在 `src/tools/__init__.py` 的 `ALL_TOOLS` 中注册
- **LLM 调用失败**：检查 `LLM_API_KEY` 和 `LLM_BASE_URL` 是否正确

---

## 九、模块调用关系（完整流程）

```
用户说话 → 唤醒词检测 → VAD 检测 → 音频采集 → STT 识别
                                                    ↓
                                       意图分类预过滤
                                      /      |       \
                                 直接指令   模糊查询   闲聊
                                    ↓        ↓        ↓
                               外部 API    LLM 处理   预设回复
                                    ↓        ↓
                               执行操作   Function Call
                                            ↓
                                          外部 API
                                            ↓
                                  Orchestrator 协调
                                    ↓          ↓
                                TTS 合成 ← LLM 生成
                                    ↓
                               数字人渲染 → 用户播放
                                            ↑
                                       对话记忆持久化
```
