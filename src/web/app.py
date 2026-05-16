"""智能家居助手 - 多模态 Web 聊天界面 (Gradio)。

支持：
- 文字对话 → AI 语音播报
- 语音输入（麦克风录音 → STT → 文字）
- 文件上传（PDF / DOCX / TXT → 提取文字 → Agent 分析）
- SQLite 对话记忆 + 自动摘要
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import gradio as gr

from src.memory import get_chat_memory, invoke_with_memory
from src.web.file_reader import read_file
from src.web.stt import transcribe
from src.web.tts import synthesize

SESSION_ID = "web_user_001"


# ============================================================
# 回调函数
# ============================================================

def add_message(chat_history, user_message):
    if user_message:
        chat_history.append({"role": "user", "content": user_message})
    return chat_history, ""


def execute_chain(chat_history):
    user_message = chat_history[-1]["content"]
    result = invoke_with_memory(user_message, SESSION_ID)
    chat_history.append({"role": "assistant", "content": result})
    audio = synthesize(result)
    return chat_history, audio


def process_voice(audio_path, chat_history):
    """语音输入回调：录音 → STT → 加入对话 → 调用 Agent → TTS 播报。"""
    if audio_path is None:
        return chat_history, gr.skip()
    text = transcribe(audio_path)
    chat_history.append({"role": "user", "content": f"[Voice] {text}"})
    result = invoke_with_memory(text, SESSION_ID)
    chat_history.append({"role": "assistant", "content": result})
    audio = synthesize(result)
    return chat_history, audio


def process_file(file_path, chat_history):
    """文件上传回调：提取文字 → 加入对话 → 调用 Agent → TTS 播报。"""
    if file_path is None:
        return chat_history, gr.skip()
    text = read_file(file_path)
    label = Path(file_path).name
    user_msg = f"[File: {label}]\n{text[:3000]}"
    chat_history.append({"role": "user", "content": user_msg})
    prompt = f"用户上传了文件《{label}》，内容如下。请用中文简要概括文件要点：\n\n{text[:3000]}"
    result = invoke_with_memory(prompt, SESSION_ID)
    chat_history.append({"role": "assistant", "content": result})
    audio = synthesize(result)
    return chat_history, audio


def clear_memory():
    get_chat_memory(SESSION_ID).clear()
    return [], None


# ============================================================
# Gradio 界面
# ============================================================

with gr.Blocks(title="Smart Home Assistant - Multimodal") as block:
    gr.Markdown("# Smart Home Assistant")
    gr.Markdown("Text / Voice / File Upload | TTS auto-play | SQLite Memory")

    chatbot = gr.Chatbot(height=420, label="Chat")
    tts_audio = gr.Audio(label="AI Voice", autoplay=True, visible=True)

    with gr.Row():
        with gr.Column(scale=3):
            user_input = gr.Textbox(
                placeholder="Type your message...",
                label="Text Input",
            )
        with gr.Column(scale=1):
            submit_btn = gr.Button("Send", variant="primary")

    with gr.Row():
        with gr.Column(scale=1):
            audio_input = gr.Audio(
                sources=["microphone"],
                type="filepath",
                label="Voice Input",
            )
        with gr.Column(scale=1):
            file_input = gr.File(
                label="Upload File (PDF/DOCX/TXT)",
                file_types=[".pdf", ".docx", ".txt"],
            )

    clear_btn = gr.Button("Clear Memory")

    # ---- 事件绑定 ----

    # 文字发送 → TTS 播报
    chat_msg = user_input.submit(
        add_message, [chatbot, user_input], [chatbot, user_input]
    )
    chat_msg.then(execute_chain, chatbot, [chatbot, tts_audio])

    submit_btn.click(
        add_message, [chatbot, user_input], [chatbot, user_input]
    ).then(execute_chain, chatbot, [chatbot, tts_audio])

    # 语音输入 → TTS 播报
    audio_input.stop_recording(
        process_voice, [audio_input, chatbot], [chatbot, tts_audio]
    )

    # 文件上传 → TTS 播报
    file_input.upload(
        process_file, [file_input, chatbot], [chatbot, tts_audio]
    )

    # 清空记忆
    clear_btn.click(clear_memory, outputs=[chatbot, tts_audio])


if __name__ == "__main__":
    print("Smart Home Assistant (Multimodal + TTS) starting...")
    _, local_url, _ = block.launch(server_name="127.0.0.1")
    print(f"Local URL: {local_url}")
