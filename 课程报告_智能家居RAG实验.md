# 基于 agent的智能家居语音助手实验报告

## 一、实验目标

​		本实验旨在构建一个基于检索增强生成（RAG）技术的智能家居语音助手，将本地知识库与 LLM 相结合，实现自然语言驱动的设备控制、故障排查和场景推荐。

## 二、系统架构

本系统采用 LangGraph + LangChain 框架搭建，整体架构分为四层：

**LLM 层**：使用阿里云 DashScope 的 Qwen3.6-Plus 模型作为推理引擎，通过 OpenAI 兼容接口调用，温度参数设为 0.7，在保证回答质量的同时保持一定的创造性。



**工具层**：注册了 9 个 Function Call 工具，包括灯光控制（control_light）、空调温度设置（set_temperature）、设备状态查询（get_device_status）、音乐播放控制（play_music / pause_music / resume_music）、时间查询（get_current_time）、FAQ 检索（search_faq）以及核心的智能家居知识检索（search_smart_home_knowledge）。工具通过 LangChain 的 @tool 装饰器定义，LLM 根据用户意图自动选择并调用。

具体tools功能步骤如下：

**1.定义工具 (Define Tools)**

你需要用模型能够理解的格式（通常是 JSON Schema）来描述每个工具。这些描述必须清晰，包含工具的**名称、功能描述、参数列表及每个参数的类型**。

- **示例**：如果你定义一个天气查询工具，需要说明它接受 `city`（字符串）作为参数。

**2.将工具注入上下文 (Inject Context)**

在调用 LLM 的 API 时，将定义好的工具列表作为参数传给模型（许多主流 API 如 OpenAI、Claude、DeepSeek 均支持此字段）。

- 这一步告诉模型：“你拥有这些工具，如果用户的问题涉及这些领域，请优先使用它们。”

**3.模型决策与请求 (LLM Decision)**

用户发送请求后，模型会分析：

- **无需工具**：直接生成自然语言回答。
- **需要工具**：模型会停止生成普通文本，转而输出一个特定的 `Tool Call` 对象，其中包含**调用的函数名**和**模型生成的参数**（例如：`{"name": "get_weather", "arguments": {"city": "天津"}}`）。

**4.程序层拦截与执行 (Intercept & Execute)**

这是实现的关键：你的程序代码需要监测模型的输出。

- **拦截**：检测到模型输出 `tool_calls` 请求。
- **执行**：解析参数，调用本地真正的函数（例如调用实际的天气查询 API）。
- **安全校验**：在执行前验证参数是否符合预期，防止恶意调用或参数错误。

**5.回填结果并完成交互 (Feedback Loop)**

获取工具的返回结果后，你需要将其重新塞回给 LLM。

- **构建消息流**：
  1. 用户原提问。
  2. 模型发出的 Tool Call 请求。
  3. 工具的执行结果（作为 `tool` 类型的消息）。
- **最终生成**：模型读取到工具的执行结果后，会将这些事实数据汇总，生成最终的自然语言回复给用户。



**RAG 检索层**：为了增强大模型llm的检索增强能力和避免大模型的幻觉问题、提高系统的透明度和可追溯性。系统内置了 15 条涵盖灯光控制、空调设置、设备离线、网络网关、场景联动、音乐播放、Home Assistant 接入、隐私安全、老人儿童关怀等 9 个分类的智能家居 QA 知识库。

检索流程为：首先通过智谱 Embedding-2 模型将用户查询和知识库问题分别转换为 1024 维向量，然后计算余弦相似度，返回相似度最高的 3 条结果（阈值 0.35）。

Embedding 采用懒加载策略，首次检索时计算并缓存在内存中。



**记忆层**：基于 SQLite 实现对话持久化存储，支持多会话隔离。当对话轮次超过 2 轮（4 条消息）时，自动将早期对话压缩为摘要存入数据库，保留最近 2 轮原文，有效在提升大模型记忆的同时减少内存的消耗。

## 三、RAG 实现细节

Embedding 接口调用采用直接 HTTP 请求方式，以避免与 LangGraph CLI 的依赖冲突。核心代码实现如下：

```python
def _embed(texts: list[str]) -> list[list[float]]:
    response = requests.post(
        _get_embedding_base_url(),
        headers={"Authorization": f"Bearer {_get_embedding_api_key()}"},
        json={"model": _get_embedding_model(), "input": texts},
        timeout=30,
    )
    payload = response.json()
    data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
    return [item["embedding"] for item in data]
```

检索时对每条知识库文档计算余弦相似度并排序：

```python
def _cosine_similarity(a, b):
    a_arr, b_arr = np.array(a, float), np.array(b, float)
    denom = np.linalg.norm(a_arr) * np.linalg.norm(b_arr)
    return float(np.dot(a_arr, b_arr) / denom) if denom != 0 else 0.0
```

系统的 Agent Prompt 明确指示 LLM：当用户询问智能家居知识、设备故障排查、场景联动、节能建议、Home Assistant 接入、隐私安全等问题时，优先调用 search_smart_home_knowledge 工具检索本地知识库，基于检索结果回答，不编造未检索到的内容。

## 四、多模态交互

前端基于 Gradio 构建 Web 聊天界面，支持三种交互方式：

文字输入（键盘输入后 TTS 语音播报回复）

语音输入（麦克风录音，通过智谱 GLM-ASR-2512 转为文字后送入 Agent）

文件上传（支持 PDF/DOCX/TXT，提取文字后由 Agent 分析）。

语音合成采用智谱 GLM-TTS 模型，默认音色为"tongtong"。

## 五、实验结果与验证

通过以下测试验证了系统功能：

1. **RAG 检索测试**：对"客厅灯打不开怎么办""空调设置多少度比较省电""设备离线怎么处理"三个典型查询分别进行检索，均成功返回匹配度 0.35 以上的相关知识点，结果准确。

2. **Agent 工具注册验证**：导入 agent 模块后确认编译图支持 invoke 调用，且 search_smart_home_knowledge 正确出现在 ALL_TOOLS 列表中。

3. **端到端对话测试**：通过 Gradio 界面进行了完整的文字对话、语音输入和文件上传测试，系统能正确调用工具并返回结果。

## 六、局限性与改进方向

当前系统存在以下局限：Embedding 向量仅在内存中懒加载，未持久化到磁盘，重启后需重新计算；知识库规模较小（15 条），覆盖场景有限；设备控制工具为本地模拟实现，未接入真实智能家居设备 API。未来可改进方向包括：引入向量数据库（如 ChromaDB 或 FAISS）实现持久化存储和高效检索；扩充知识库至数百条，覆盖更多设备品牌和故障场景；对接 Home Assistant API 实现真实设备控制；引入多模态 Embedding 支持图片故障识别。

## 七、总结

本实验成功构建了一个基于 RAG 技术的智能家居语音助手，通过将智谱 Embedding-2 向量检索与 Qwen3.6-Plus 大语言模型相结合，实现了对智能家居领域知识的精准检索和自然语言回答。系统架构清晰、模块化程度高，新增工具和知识条目只需简单配置即可扩展，为后续接入真实设备和完善功能奠定了良好基础。