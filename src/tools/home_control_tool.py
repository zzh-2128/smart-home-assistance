"""智能家居控制工具 —— 本地模拟实现。

无需外部 API Key，可直接使用。
"""

from langchain_core.tools import tool


@tool
def control_light(room: str, action: str = "toggle") -> str:
    """控制指定房间的灯光。

    Args:
        room: 房间名称，如"客厅"、"卧室"、"厨房"
        action: 操作类型，"on"(开)、"off"(关)、"toggle"(切换)

    Returns:
        操作结果描述
    """
    action_map = {"on": "已打开", "off": "已关闭", "toggle": "已切换"}
    result = action_map.get(action, f"已执行 {action}")
    return f"{room}的灯光{result}"


@tool
def set_temperature(room: str, temperature: float) -> str:
    """设置指定房间的空调温度。

    Args:
        room: 房间名称
        temperature: 目标温度（摄氏度）

    Returns:
        操作结果描述
    """
    if temperature < 16:
        return f"温度 {temperature}°C 过低，已调整为最低 16°C"
    if temperature > 30:
        return f"温度 {temperature}°C 过高，已调整为最高 30°C"
    return f"{room}的空调已设置为 {temperature}°C"


@tool
def get_device_status(device_name: str) -> str:
    """查询指定智能设备的状态。

    Args:
        device_name: 设备名称

    Returns:
        设备当前状态描述
    """
    return f"{device_name} 当前状态：在线，运行正常"


# 本地测试
if __name__ == "__main__":
    print(f"工具名称: {control_light.name}")
    print(f"工具描述: {control_light.description}")
    print(control_light.invoke({"room": "客厅", "action": "on"}))
