"""音乐播放工具 —— 本地模拟实现。

无需外部 API Key，可直接使用。
"""

from langchain_core.tools import tool


@tool
def play_music(song_name: str, artist: str = "") -> str:
    """播放指定的歌曲或音乐。

    Args:
        song_name: 歌曲名称
        artist: 歌手名（可选）

    Returns:
        播放结果描述
    """
    if artist:
        return f"正在播放 {artist} 的《{song_name}》"
    return f"正在播放《{song_name}》"


@tool
def pause_music() -> str:
    """暂停当前音乐播放。

    Returns:
        操作结果描述
    """
    return "音乐已暂停"


@tool
def resume_music() -> str:
    """恢复当前音乐播放。

    Returns:
        操作结果描述
    """
    return "音乐已恢复播放"


# 本地测试
if __name__ == "__main__":
    print(play_music.name)
    print(play_music.description)
    print(play_music.invoke({"song_name": "晴天", "artist": "周杰伦"}))
