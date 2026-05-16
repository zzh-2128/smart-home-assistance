"""智能家居助手 —— 启动入口。

用法:
    python app.py           # Web 聊天界面（文字/语音/文件）
    python main.py          # 同上
    langgraph dev            # LangGraph Studio 调试
"""
from src.web.app import block

if __name__ == "__main__":
    print("Smart Home Assistant (Multimodal) starting...")
    _, local_url, _ = block.launch(server_name="127.0.0.1")
    print(f"Local URL: {local_url}")
