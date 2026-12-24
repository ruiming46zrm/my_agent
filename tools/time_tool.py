"""获取本机时间的示例工具。"""

from datetime import datetime
from typing import Dict

from tool_registry import ToolRegistry


def get_current_time(_arguments: Dict[str, object]) -> str:
    """返回运行本程序的机器当前时间，并保留本机时区偏移。"""
    if _arguments:
        raise ValueError("get_current_time 不接受参数")
    return datetime.now().astimezone().isoformat(timespec="seconds")


def register_time_tool(registry: ToolRegistry) -> None:
    """向注册表添加 get_current_time 工具。"""
    registry.register(
        name="get_current_time",
        description="获取运行本程序的机器上的当前时间。",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False,
        },
        handler=get_current_time,
    )
