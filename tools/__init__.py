"""内置工具集合及统一注册入口。"""

from tool_registry import ToolRegistry
from tools.time_tool import register_time_tool
from tools.weather_tool import register_weather_tool


def register_builtin_tools(registry: ToolRegistry) -> None:
    """将项目内置工具注册到给定注册表。

    main.py 在创建 Agent 前调用此函数。新增内置工具时，在这里增加它的注册
    函数即可；SimpleToolAgent 不需要知道具体工具的存在。
    """
    register_time_tool(registry)
    register_weather_tool(registry)
