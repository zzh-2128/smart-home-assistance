# 智能家居LLM助手项目记忆

## 项目概述

基于LLM的智能家居助手，能力包括：
- 输入：TTS(STT)语音转文字
- 输出：文字转语音TTS + 数字人形象
- Action：通过Function Call调用外部API（如音乐播放）

## 一、实现流程与技术栈

### 整体流程
```
用户语音 → 唤醒词检测(Wake Word) → 语音活动检测(VAD) → 语音识别(STT) → 意图分类预过滤 → LLM理解意图 → Function Call调用外部API → 生成回复 → TTS语音合成 → 数字人播报
```

### 增强流程说明

```
① 唤醒词检测（新增）：持续监听"助手/小爱"等热词，只有唤醒后才启动VAD，避免误触发
② 意图分类预过滤（新增）：轻量分类器区分"直接指令/模糊查询/闲聊"，直接指令跳过LLM
③ 流式处理：STT部分结果 → 流式LLM → 分块TTS，各阶段重叠执行以达成 <1.5s 延迟
④ 打断机制（新增）：用户可在助手说话时随时打断，系统自动取消当前回复并重新开始
⑤ 对话记忆（新增）：环形缓冲区存储对话历史 + SQLite持久化长期记忆
```

### 推荐技术栈

| 模块 | 推荐技术方案 | 说明 |
|------|-------------|------|
| **唤醒词检测** | Porcupine / OpenWakeWord | 端侧持续监听，唤醒后才启动VAD，支持自定义热词 |
| **VAD（语音活动检测）** | Silero VAD / sherpa-onnx | 端侧实时检测人声，灵敏度可调 |
| **意图分类预过滤** | DistilBERT / 关键词路由 | 轻量分类，直接指令跳过LLM，减少40-60% LLM调用 |
| **STT（语音识别）** | Whisper | 支持多语言，方言效果优秀 |
| **LLM（大模型）** | DeepSeek | 要求支持 langchian的tools工具调用 |
| **对话记忆（新增）** | SQLite + 环形缓冲区 + RAG摘要 | 滑动窗口管理，长期记忆持久化 |
| **TTS（语音合成）** | Cartesia / Elevenlabs / Coqui TTS（离线） | 支持情感化输出，多音色可选 |
| **数字人** | wavezkip | 实时对话场景推荐API方案 |
| **Function Call** | 使用langchain的tools进行外部api调用 | 定义JSON Schema调用外部API |

---

## 二、系统结构图与数据流

### 系统结构图

```
┌─────────────────────────────────────────────────────────────────────────────────────┐
│                           用户端设备                                      │
│  ┌─────────────────────────────────────────────────────────────────┐    │
│  │  ┌─────────┐   ┌────────────┐   ┌─────────┐   ┌─────────┐    │    │
│  │  │ 麦克风  │→│ 唤醒词检测 │→│  VAD   │→│  扬声器 │    │    │
│  │  └─────────┘   │(Porcupine)│   └─────────┘   └─────────┘    │    │
│  │                └────────────┘                                    │    │
│  └─────────────────────────────────────────────────────────────────┘    │
└───────────────────────────────────────────────────────────────────────┘
        │                              ↑
        │ 音频流                       │ 音频流
        ▼                              │
┌───────────────────────────────────────────────────────────────────────┐
│                           云端服务层                                      │
│  ┌──────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │  WebRTC  │───▶│   STT 服务    │───▶│ 意图分类预过滤│              │
│  │  传输层  │    │ (Deepgram)   │    │(轻量分类器)  │              │
│  └──────────┘    └──────────────┘    └──────┬───────┘              │
│                                              │                          │
│                          ┌───────────────────┼───────────────────┐    │
│                          │                   │                   │    │
│                    ┌─────▼─────┐      ┌──────▼──────┐            │    │
│                    │  直接指令  │      │   LLM 服务   │            │    │
│                    │ (跳过LLM)  │      │ (DeepSeek)  │            │    │
│                    └─────┬─────┘      └──────┬──────┘            │    │
│                          │                   │                   │    │
│                          │            ┌──────▼──────┐            │    │
│                          │            │             │            │    │
│                          │            │ toos模块     │            │    │
│                          │            └──────┬──────┘            │    │
│                          │                   │                   │    │
│      ┌───────────────────┼───────────────────┼─────────────┐     │    │
│      │                   │                   │             │     │    │
│ ┌────▼─────┐     ┌──────▼──────┐    ┌──────▼──────┐      │   │    │
│ │ 记忆模块  │     │  音乐API    │    │ 家居设备API  │      │   │    │
│ │(SQLite+  │     │(QQ音乐等)   │    │(Home Asst)  │      │   │    │
│ │ 环形缓冲) │     └───────────┘    └───────────┘      │   │    │
│ └──────────┘                                                         │    │
│                                                                     │    │
│                          ┌────────────────┐  ┌──────────────┐      │    │
│                  LLM────▶│ Orchestrator  │──▶│  TTS 服务   │      │    │
│                          │(打断/降级管理)│  │(Cartesia)   │      │    │
│                          └────────────────┘  └──────┬───────┘      │    │
│                                                      │             │    │
│                                               ┌─────▼──────────┐  │    │
│                                               │   数字人渲染   │  │    │
│                                               │(wavezlip)  │  │    │
│                                               └───────────────┘  │    │
└─────────────────────────────────────────────────────────────────────┘
```

### 数据流说明

```
① 唤醒词检测：持续监听音频流，检测到"助手/小爱"等热词后激活系统
② 音频采集 → WebRTC传输 → STT识别为文本（流式部分结果）
③ 意图分类预过滤：区分"直接指令/模糊查询/闲聊"
   - 直接指令（如"打开灯"）→ 直接路由到对应API，跳过LLM
   - 模糊查询 → 发送给LLM处理
   - 闲聊 → 预设回复
④ 文本 → 发送给LLM → LLM解析意图并决定是否调用工具
⑤ 对话记忆：从SQLite/环形缓冲区加载历史上下文，注入LLM prompt
⑥ 如需调用外部API → 使用langchain的tools触发API调用（含重试+熔断）
⑦ 获取API返回结果 → 整合到LLM上下文生成回复
⑧ 回复文本 → 经 Orchestrator 协调 → TTS分块合成 + 数字人渲染（流式并行）
⑨ 音频+视频流返回用户端播放
⑩ 对话记忆持久化：将本轮对话存入SQLite，管理上下文窗口
```

---

## 三、各模块技术实现方法

| 模块 | 技术实现方法 | 模型/工具 |
|------|------------|----------|
| **唤醒词检测(新增)** | 端侧持续监听音频流，热词匹配后激活系统 | OpenWakeWord |
| **语音采集** | WebRTC全双工 AEC回声消除 + 降噪 | WebRTC, RNNoise |
| **VAD检测** | 端侧实时语音活动检测，判断是否有人声开始 | Silero VAD, sherpa-onnx |
| **意图分类(新增)** | 轻量文本分类，区分指令/查询/闲聊，直接指令跳过LLM | DistilBERT, 关键词路由 |
| **STT** | 流式语音识别，支持多语言和方言 | Whisper |
| **LLM意图理解** | 大模型理解用户意图，进行对话管理 | deepseek-r1（开源模型） |
| **Function Call** | 定义工具JSON Schema，LLM自动选择调用 | LangChain Agents,Tools |
| **对话记忆(新增)** | 环形缓冲区管理短期上下文，SQLite持久化长期记忆，RAG摘要压缩 | SQLite, RingBuffer, FAISS |
| **外部API调用** | HTTP/RESTful API调用音乐/家居等第三方服务 | httpx, aiohttp |
| **降级管理(新增)** | 模块故障时自动切换备用方案，保证系统可用 | DegradationManager(自定义) |
| **Orchestrator(新增)** | 全双工对话编排，打断处理，超时管理，context生命周期 | Orchestrator(自定义) |
| **TTS语音合成** | 文本转语音，支持多种音色，情感化输出 | Cartesia, Elevenlabs, Coqui TTS(离线) |
| **数字人视频渲染** | 音频驱动唇型同步，头部表情动作生成 | wavezlip |

---

## 四、工程文件结构

### 目录结构

```
smart_home_assistant/
├── config/                          # 配置文件
│   ├── __init__.py
│   ├── config.py                   # 主配置（API地址、模型参数）
│   └── prompt_templates.py         # LLM提示词模板

├── audio/                         # 音频处理模块
│   ├── __init__.py
│   ├── audio_capture.py           # 麦克风录音、音频流采集
│   ├── audio_player.py            # 音频播放
│   ├── webrtc_processing.py       # AEC回声消除+降噪（WebRTC）
│   └── speaker_identification.py  # 声纹识别（用户身份）

├── wake_word/                    # 唤醒词检测模块（新增）
│   ├── __init__.py
│   ├── base_wake_word.py         # 唤醒词抽象基类
│   └── porcupine_wake_word.py    # Porcupine热词检测

├── stt/                          # 语音识别模块
│   ├── __init__.py
│   ├── base_stt.py               # STT抽象基类（含stream流式接口）
│   ├── deepgram_stt.py           # Deepgram在线识别
│   └── whisper_stt.py            # Whisper离线识别

├── intent/                       # 意图分类模块（新增）
│   ├── __init__.py
│   ├── intent_classifier.py      # 意图分类器（指令/查询/闲聊）
│   └── intent_routes.py          # 意图路由（直接指令跳过LLM）

├── llm/                          # 大语言模型模块
│   ├── __init__.py
│   ├── base_llm.py               # LLM抽象基类（含stream流式接口）
│   ├── ollama_llm.py             # Ollama本地LLM
│   ├── openai_llm.py             # OpenAI兼容API调用
│   └── tools/                    # Function Call工具
│       ├── __init__.py
│       ├── base_tool.py
│       ├── music_tool.py
│       └── home_control_tool.py 

├── memory/                       # 记忆模块（新增）
│   ├── __init__.py
│   ├── conversation_store.py     # 对话历史（环形缓冲区+SQLite）
│   ├── long_term_memory.py       # 长期记忆（用户偏好/设备配置）
│   └── context_manager.py        # Context窗口管理（滑动窗口/RAG）

├── tts/                          # 语音合成模块
│   ├── __init__.py
│   ├── base_tts.py               # TTS抽象基类（含stream流式接口）
│   ├── cartesia_tts.py           # Cartesia在线TTS
│   └── coqui_tts.py              # Coqui TTS（离线开源）

├── vad/                          # 语音活动检测
│   ├── __init__.py
│   └── silero_vad.py             # Silero VAD

├── digital_human/                # 数字人模块（外接GPU/云端）
│   ├── __init__.py
│   ├── base_digital_human.py
│   ├── remote_client.py          # 远程API客户端
│   └── sadtalker_client.py       # SadTalker客户端（需GPU）

├── api/                          # 外部API集成
│   ├── __init__.py
│   ├── base_api.py
│   ├── qq_music_api.py           # QQ音乐API
│   ├── miot_api.py               # 米家IoT API（可选）
│   └── home_assistant_api.py     # Home Assistant API（主要入口）

├── pipeline/                     # 处理管道
│   ├── __init__.py
│   ├── orchestrator.py           # 对话编排层（新增：打断/超时/生命周期）
│   ├── degradation_manager.py    # 降级管理（新增：故障转移/优雅降级）
│   └── voice_pipeline.py         # 语音交互管道

├── server/                       # 服务端
│   ├── __init__.py
│   ├── app.py                    # FastAPI应用
│   ├── websocket_server.py
│   ├── middleware/
│   │   ├── __init__.py
│   │   ├── auth.py               # WebSocket认证
│   │   └── rate_limit.py         # 速率限制
│   └── routes/
│       ├── __init__.py
│       └── api_routes.py

├── monitoring/                   # 可观测性（新增）
│   ├── __init__.py
│   ├── tracing.py                # OpenTelemetry链路追踪
│   ├── metrics.py                # Prometheus指标
│   └── structured_logger.py      # 结构化日志

├── docker/                       # Docker相关
│   ├── Dockerfile.amd64          # x86_64 GPU服务镜像
│   ├── docker-compose.yml
│   └── startup.sh

├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_vad.py
│   │   ├── test_stt.py
│   │   ├── test_llm.py
│   │   ├── test_tts.py
│   │   ├── test_tools.py
│   │   ├── test_orchestrator.py
│   │   ├── test_wake_word.py
│   │   └── test_pipeline.py
│   ├── integration/
│   │   ├── test_api_connections.py
│   │   └── test_websocket.py
│   └── fixtures/
│       ├── sample_audio.pcm
│       └── mock_responses/

├── logs/

├── requirements.txt
├── .env.example
├── pyproject.toml
├── CLAUDE.md
└── README.md
```

### 各文件功能说明

| 文件/目录 | 功能说明 |
|-----------|---------|
| **config/config.py** | 集中管理API密钥、服务URL、模型参数等配置 |
| **config/prompt_templates.py** | LLM系统提示词模板、对话策略模板 |
| **audio/audio_capture.py** | 麦克风流式采集，音频分片处理，16kHz采样 |
| **audio/audio_player.py** | 接收TTS音频数据并播放到扬声器 |
| **audio/webrtc_processing.py** | WebRTC AEC回声消除、RNNoise降噪预处理 |
| **audio/speaker_identification.py** | 声纹识别，区分不同用户 |
| **wake_word/base_wake_word.py** | 唤醒词检测抽象基类 |
| **wake_word/porcupine_wake_word.py** | Porcupine热词检测引擎 |
| **stt/base_stt.py** | STT抽象基类，定义识别+流式接口 |
| **stt/deepgram_stt.py** | 调用Deepgram API进行在线语音转文字 |
| **stt/whisper_stt.py** | Whisper离线语音识别 |
| **intent/intent_classifier.py** | 意图分类器，区分指令/查询/闲聊 |
| **intent/intent_routes.py** | 意图路由，直接指令跳过LLM |
| **llm/base_llm.py** | LLM抽象基类，定义生成+流式接口 |
| **llm/ollama_llm.py** | 本地Ollama服务调用 |
| **llm/openai_llm.py** | OpenAI兼容API调用（DeepSeek/Claude等） |
| **llm/tools/base_tool.py** | 工具抽象基类 |
| **llm/tools/music_tool.py** | 音乐播放工具定义（JSON Schema） |
| **llm/tools/home_control_tool.py** | 家居设备控制工具定义 |
| **memory/conversation_store.py** | 对话历史（环形缓冲区+SQLite） |
| **memory/long_term_memory.py** | 长期记忆（用户偏好/设备别名） |
| **memory/context_manager.py** | Context窗口管理（滑动窗口/RAG） |
| **tts/base_tts.py** | TTS抽象基类，定义合成+流式接口 |
| **tts/cartesia_tts.py** | Cartesia在线TTS |
| **tts/coqui_tts.py** | Coqui TTS开源离线语音合成 |
| **vad/base_vad.py** | VAD抽象基类 |
| **vad/silero_vad.py** | Silero VAD实时检测 |
| **digital_human/base_digital_human.py** | 数字人抽象基类 |
| **digital_human/remote_client.py** | 远程D-ID/HeyGen API客户端 |
| **digital_human/sadtalker_client.py** | SadTalker客户端（需GPU） |
| **api/base_api.py** | API抽象基类，含重试+熔断机制 |
| **api/qq_music_api.py** | QQ音乐API调用封装 |
| **api/miot_api.py** | 米家设备控制API（可选补充） |
| **api/home_assistant_api.py** | Home Assistant API（主要智能家居入口） |
| **pipeline/orchestrator.py** | 对话编排，打断处理/超时/生命周期 |
| **pipeline/degradation_manager.py** | 降级管理，故障转移/优雅降级 |
| **pipeline/voice_pipeline.py** | 语音交互核心管道，整合所有模块 |
| **server/app.py** | FastAPI主应用，HTTP/WebSocket接口 |
| **server/websocket_server.py** | 实时双向通信服务 |
| **server/middleware/auth.py** | WebSocket认证中间件 |
| **server/middleware/rate_limit.py** | 速率限制中间件 |
| **server/routes/api_routes.py** | API路由定义 |
| **monitoring/tracing.py** | OpenTelemetry链路追踪 |
| **monitoring/metrics.py** | Prometheus指标收集 |
| **monitoring/structured_logger.py** | 结构化JSON日志 |
| **docker/Dockerfile.amd64** | x86_64 GPU服务Docker镜像 |
| **docker/docker-compose.yml** | 一键启动编排配置 |
| **docker/startup.sh** | Docker启动脚本 |

### 模块调用关系

```
用户说话 → 唤醒词检测 → VAD检测 → 音频采集 → STT识别
                                                      ↓
                                         意图分类预过滤
                                        /      |       \
                                   直接指令  模糊查询   闲聊
                                      ↓        ↓        ↓
                                 外部API    LLM处理   预设回复
                                      ↓        ↓
                                 执行操作  Function Call
                                              ↓
                                           外部API
                                              ↓
                                    Orchestrator协调
                                      ↓          ↓
                                  TTS合成 ← LLM生成
                                      ↓
                                 数字人渲染 → 用户播放
                                              ↑
                                         对话记忆持久化
```

---

## 五、部署配置

### 部署方式：本地Docker部署（x86_64架构）

### 硬件设备：桌面级PC（带RTX 5060 GPU）
### 数字人方案：SadTalker开源（需本地GPU）

> 注意：树莓派ARM64架构无法安装RTX 5060 GPU。设计采用 x86_64 桌面级架构，
> 所有模块在同一台机器运行。如需边缘设备部署，需将音频采集/唤醒词/VAD
> 分离到树莓派，通过网络通信与GPU服务器连接。

### RTX 5060 规格

| 项目 | 规格 |
|------|------|
| GPU架构 | NVIDIA Blackwell |
| CUDA版本 | 12.x |
| 显存 | 8GB GDDR7 |
| Tensor Core | 第5代 |
| 计算能力 | 12.0 |

### GPU内存预算

| 模块 | 预估显存占用 | 说明 |
|------|-------------|------|
| SadTalker数字人 | 4-6 GB | 推理时占用 |
| ONNX推理模型 | 1-2 GB | VAD/STT/TTS |
| 本地LLM (Ollama) | 0-2 GB | 可选，可用API替代 |
| **合计** | **5-10 GB** | 8GB可能超限，需按需加载 |

**GPU内存策略**：
- 优先使用 API LLM（DeepSeek/GPT-4o）而非本地LLM，节约显存给SadTalker
- SadTalker 和 ONNX 模型分时加载，不常驻显存
- 数字人渲染可降级为纯音频，释放GPU给其他模块

### 关键注意事项

1. **实时性要求**：端到端延迟需控制在1.5s以内。采用流式处理（STT部分结果->LLM分块生成->TTS分块合成），各阶段重叠执行
2. **打断机制**：支持用户interrupting的全双工对话。Orchestrator持续监听麦克风，检测打断时取消当前回复并重新开始
3. **唤醒词检测**：使用Porcupine/OpenWakeWord监听热词，唤醒后才启动VAD，避免误触发
4. **降级策略**：每个模块定义降级链，API失败时自动切换到备用方案（在线->离线->错误提示）
5. **对话记忆**：环形缓冲区管理短期上下文，SQLite持久化长期记忆，滑动窗口防止context超限
6. **数字人方案选择**：
   - **生产级**：D-ID / HeyGen API（延迟低，效果好，收费）
   - **开发/免费**：SadTalker开源方案（需本地GPU）
7. **Function Call**：LLM通过工具调用外部API，实现真正的智能家居控制
8. **安全考虑**：WebSocket认证、速率限制、输入消毒、敏感操作验证

### Function Call 定义示例（音乐播放）

```json
{
  "name": "play_music",
  "description": "播放指定歌曲或音乐",
  "parameters": {
    "type": "object",
    "properties": {
      "song_name": {"type": "string", "description": "歌曲名称"},
      "artist": {"type": "string", "description": "歌手名"}
    },
    "required": ["song_name"]
  }
}
```

---

## 六、项目文件清单

### 已创建文件（2025-04-27）
- `README.md` - 项目文档完整版
- `requirements.txt` - 依赖包列表（含安装方式）
- `.env.example` - 环境变量配置模板
- `config/__init__.py`
- `config/config.py`
- `audio/__init__.py`
- `stt/__init__.py`
- `llm/__init__.py`
- `llm/tools/__init__.py`
- `tts/__init__.py`
- `vad/__init__.py`
- `digital_human/__init__.py`
- `api/__init__.py`
- `pipeline/__init__.py`
- `server/__init__.py`
- `server/routes/__init__.py`

### 待创建文件（核心实现）
- `audio/audio_capture.py`
- `audio/audio_player.py`
- `audio/webrtc_processing.py`
- `audio/speaker_identification.py`
- `wake_word/__init__.py`
- `wake_word/base_wake_word.py`
- `wake_word/porcupine_wake_word.py`
- `stt/base_stt.py`
- `stt/deepgram_stt.py`
- `stt/whisper_stt.py`
- `intent/__init__.py`
- `intent/intent_classifier.py`
- `intent/intent_routes.py`
- `llm/base_llm.py`
- `llm/ollama_llm.py`
- `llm/openai_llm.py`
- `llm/tools/base_tool.py`
- `llm/tools/music_tool.py`
- `llm/tools/home_control_tool.py`
- `memory/__init__.py`
- `memory/conversation_store.py`
- `memory/long_term_memory.py`
- `memory/context_manager.py`
- `tts/base_tts.py`
- `tts/cartesia_tts.py`
- `tts/coqui_tts.py`
- `vad/base_vad.py`
- `vad/silero_vad.py`
- `digital_human/base_digital_human.py`
- `digital_human/remote_client.py`
- `digital_human/sadtalker_client.py`
- `api/base_api.py`
- `api/qq_music_api.py`
- `api/miot_api.py`
- `api/home_assistant_api.py`
- `pipeline/orchestrator.py`
- `pipeline/degradation_manager.py`
- `pipeline/voice_pipeline.py`
- `server/app.py`
- `server/websocket_server.py`
- `server/middleware/__init__.py`
- `server/middleware/auth.py`
- `server/middleware/rate_limit.py`
- `server/routes/api_routes.py`
- `monitoring/__init__.py`
- `monitoring/tracing.py`
- `monitoring/metrics.py`
- `monitoring/structured_logger.py`
- `docker/Dockerfile.amd64`
- `docker/docker-compose.yml`
- `docker/startup.sh`
- `config/prompt_templates.py`
- `tests/__init__.py`
- `tests/conftest.py`
- `tests/unit/test_vad.py`
- `tests/unit/test_stt.py`
- `tests/unit/test_llm.py`
- `tests/unit/test_tts.py`
- `tests/unit/test_tools.py`
- `tests/unit/test_orchestrator.py`
- `tests/unit/test_wake_word.py`
- `tests/unit/test_pipeline.py`
- `tests/integration/test_api_connections.py`
- `tests/integration/test_websocket.py`

### 工作目录
`E:\桌面\dl-task`
