"""语音合成 (Text-to-Speech) —— 智谱 GLM-TTS。

将 AI 回复文字转为语音，支持多种音色。
"""

from __future__ import annotations

import os
import tempfile

import requests
from dotenv import load_dotenv

load_dotenv()

TTS_API_KEY = os.getenv("TTS_API_KEY", "")
TTS_BASE_URL = os.getenv("TTS_BASE_URL", "https://open.bigmodel.cn/api/paas/v4/audio/speech")
TTS_MODEL = os.getenv("TTS_PROVIDER", "glm-tts")
TTS_VOICE = os.getenv("TTS_VOICE", "tongtong")


def synthesize(text: str, voice: str | None = None) -> str | None:
    """将文字合成为 WAV 音频文件。

    Args:
        text: 要合成的文字
        voice: 音色名称，默认 tongtong

    Returns:
        WAV 文件路径；失败时返回 None
    """
    if not TTS_API_KEY or not text:
        return None

    payload = {
        "model": TTS_MODEL,
        "input": text[:500],
        "voice": voice or TTS_VOICE,
        "response_format": "wav",
    }
    headers = {
        "Authorization": f"Bearer {TTS_API_KEY}",
        "Content-Type": "application/json",
    }

    try:
        resp = requests.post(TTS_BASE_URL, json=payload, headers=headers, timeout=30)
        if resp.status_code == 200 and resp.headers.get("content-type", "").startswith("audio"):
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tmp.write(resp.content)
            tmp.close()
            return tmp.name
        else:
            print(f"[TTS] error {resp.status_code}: {resp.text[:200]}")
            return None
    except Exception as e:
        print(f"[TTS] exception: {e}")
        return None
