"""语音识别 (Speech-to-Text) —— 智谱 GLM-ASR-2512。

将麦克风录音转为文字，无需 Google API。
"""

from __future__ import annotations

import os

import requests
from dotenv import load_dotenv

load_dotenv()

STT_API_KEY = os.getenv("STT_API_KEY", "")
STT_BASE_URL = os.getenv("STT_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/audio/transcriptions")
STT_MODEL = os.getenv("STT_PROVIDER", "glm-asr-2512")


def transcribe(audio_path: str, language: str = "zh") -> str:
    """将音频文件转为文字（智谱 GLM-ASR）。

    Args:
        audio_path: 音频文件路径（WAV 格式）
        language: 识别语言，默认中文

    Returns:
        识别出的文字；失败时返回错误提示
    """
    if not STT_API_KEY:
        return "[语音识别] 未配置 STT_API_KEY"

    try:
        with open(audio_path, "rb") as f:
            files = {"file": (os.path.basename(audio_path), f)}
            payload = {"model": STT_MODEL, "stream": "false"}
            headers = {"Authorization": f"Bearer {STT_API_KEY}"}
            resp = requests.post(
                STT_BASE_URL, data=payload, files=files, headers=headers, timeout=30
            )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("text", str(data))
        else:
            return f"[语音识别] API 错误 {resp.status_code}: {resp.text[:200]}"
    except requests.exceptions.Timeout:
        return "[语音识别] 请求超时，请重试"
    except Exception as e:
        return f"[语音识别] 错误: {e}"
