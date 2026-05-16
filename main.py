"""智能家居助手 - 多模态 Web 聊天界面。

支持文字、语音、文件上传。

用法:
    python main.py
"""
from src.web.app import block

if __name__ == "__main__":
    print("Smart Home Assistant (Multimodal) starting...")
    _, local_url, _ = block.launch(server_name="127.0.0.1")
    print(f"Local URL: {local_url}")
