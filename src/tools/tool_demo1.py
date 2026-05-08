"""工具编写示例 —— 所有新工具请按此格式编写。

格式要求：
1. 使用 @tool 装饰器声明工具
2. 函数名 = 工具名称（LLM 通过名称调用）
3. docstring = 工具描述（LLM 据此决定是否调用）
4. 参数需有类型注解和描述
5. 返回值建议为字符串（方便 LLM 理解）
"""

import datetime

from langchain_core.tools import tool


@tool
def get_current_time(dummy: str = "") -> str:
    """获取当前的时间和日期。

    Returns:
        返回当前的时间和日期，该信息是一个文本字符串。
    """
    now = datetime.datetime.now()
    return f"当前时间是: {now.strftime('%Y年%m月%d日 %H:%M:%S')} ({now.strftime('%A')})"


# 本地测试
if __name__ == "__main__":
    print(get_current_time.name)
    print(get_current_time.args)
    print(get_current_time.description)
    print(get_current_time(dummy="hello"))
