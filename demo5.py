# 导入 LangChain 相关模块
from langchain_community.chat_message_histories import SQLChatMessageHistory  # SQL消息历史存储
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # 提示模板
from langchain_core.runnables import RunnablePassthrough  # 链式处理工具
from langchain_core.messages import AIMessage, HumanMessage
from chatopenai_llm import llm  # 自定义LLM模型
import gradio as gr

prompts = ChatPromptTemplate.from_messages([
    ('system', "{system_message}"),  # 动态注入系统消息
    MessagesPlaceholder(variable_name='chat_history', optional=True),  # 历史消息占位符
    ('human', '{input}')  # 用户输入
])

# 构建基础链：提示模板 -> LLM
chain = prompts | llm


def get_session_history(session_id: str):
    """
    获取指定会话的消息历史
    :param session_id: 会话唯一标识符
    :return: SQLChatMessageHistory 对象，存储在 SQLite 数据库中
    """
    return SQLChatMessageHistory(
        session_id=session_id,
        connection='sqlite:///memory.db',  # SQLite 数据库连接字符串
    )


def summarize_message(current_input):
    """
    剪辑和摘要上下文历史记录
    将较长的对话历史压缩为摘要，保留关键信息
    :param current_input: 包含 session_id 的输入数据
    :return: 包含原始消息和摘要的字典
    """
    # 从输入数据中获取 session_id
    session_id = current_input['session_id']
    if not session_id:
        raise ValueError("session_id is required")

    # 获取该会话的完整消息历史
    chat_history = get_session_history(session_id)
    stored_messages = chat_history.messages

    # 如果消息数少于等于2条，无需摘要，直接返回
    if len(stored_messages) <= 2:
        return {
            "original_messages": stored_messages,
            "summary": None
        }

    # 保留最后两条消息，对前面的消息进行摘要
    last_two_messages = stored_messages[-2:]
    messages_to_summarize = stored_messages[:-2]

    # 构建摘要提示模板
    summarization_prompt = ChatPromptTemplate.from_messages([
        ('system', "请将以下对话历史压缩为一条保留关键信息的摘要消息"),
        MessagesPlaceholder(variable_name='chat_history'),
        ("human", "请生成包含上述对话核心内容的摘要，保留重要事实和决策过程")
    ])

    # 构建摘要链
    summarization_chain = summarization_prompt | llm

    # 调用摘要链生成摘要
    summary_message = summarization_chain.invoke({"chat_history": messages_to_summarize})

    # 返回结构化结果：最后两条消息 + 摘要
    return {
        "original_messages": last_two_messages,
        "summary": summary_message.content
    }


# 构建最终处理链
# 流程：1. 摘要历史消息 -> 2. 组装输入数据 -> 3. 调用带历史的链
final_chain = (
    # 第一步：调用摘要函数处理历史消息
    RunnablePassthrough.assign(messages_summarized=summarize_message)

    # 第二步：组装输入参数
    | RunnablePassthrough.assign(
        input=lambda x: x['input'],  # 用户输入
        chat_history=lambda x: x['messages_summarized']['original_messages'],  # 保留的原始消息
        # 构建系统消息，包含摘要
        system_message=lambda x: f"你是一个乐于助人的助手。尽你所能回答问题。摘要：{x['messages_summarized']['summary']}" \
            if x['messages_summarized']['summary'] else "你是一个乐于助人的助手。尽你所能回答问题。"
    )

    # 第三步：直接调用基础链（chat_history 由第二步手动注入）
    | chain
)


def invoke_with_memory(input_text, session_id):
    """调用链并自动保存本轮对话到数据库"""
    result = final_chain.invoke(
        {'input': input_text, 'session_id': session_id},
        {'configurable': {'session_id': session_id}}
    )
    chat_history = get_session_history(session_id)
    chat_history.add_message(HumanMessage(content=input_text))
    chat_history.add_message(AIMessage(content=result.content))
    return result



# ==================== 测试示例 ====================

# 第一次调用：用户说想画一只猫
result1 = final_chain.invoke(
    {'input': '我想画一只猫', 'session_id': '123456'},  # 输入数据包含 session_id
    {'configurable': {'session_id': '123456'}}  # 配置 session_id
)
print("第一次对话结果:", result1)

# 第二次调用：用户询问之前说过想画什么（测试上下文理解）
result2 = final_chain.invoke(
    {'input': '我想画什么？', 'session_id': '123456'},
    {'configurable': {'session_id': '123456'}}
)
print("第二次对话结果:", result2)

result3 = final_chain.invoke(
    {'input': '我想画什么？', 'session_id': '123456'},
    {'configurable': {'session_id': '123456'}}
)
print("第二次对话结果:", result3)


#开发web界面
def get_last_user_after_assistant(history):
    """反向遍历找到最后一个assistant的位置，并返回后面所有的user消息"""
    if not history:
        return None
    if history[-1]["role"]=="assistant":
        return None

    last_assistant_idx=-1
    for i in range(len(history)-1,-1,-1):
        if history[i]["role"]=="assistant":
            last_assistant_idx=i
            break
    #如果没有找到assistant
    if last_assistant_idx==-1:
        return history
    else:
        return history[last_assistant_idx+1:]


def add_message(history,message):
    """将用户的消息添加到聊天记录中"""
    for m in message['files']:
        print(m)
        history.append({'role':'user','content':{'path':m}})
    if message['text'] is not None:
        history.append({'role':'message','content':{'text':message['text']}})
    return history,gr.MultimodalTextbox(value=None,interactive=False)

def submit_message(history):
    """提交用户消息,生成机器人回复"""
    user_messages=get_last_user_after_assistant(history)
    print(user_messages)


with gr.Blocks(title="多模态的聊天机器人") as block:

    #聊天历史记录
    chatbot = gr.Chatbot(type='messages',height=500, label='聊天机器人',bubble_full_width=False)

    chat_input=gr.MultimodalTextbox(
        interactive=True,
        file_types=['image','.wav','.mp4']
        file_count='multiple',
        placeholder='请输入或上传文件',
        show_label=False,
        sources=["microphone","upload"]
    )
    chat_input.submit(
        add_message,
        [chatbot,chat_input],
        [chatbot,chat_input]
    ).then(
        submit_message,
        [chatbot],
        [chatbot]
    )



if __name__ == '__main__':
    block.launch(theme=gr.themes.Soft())


