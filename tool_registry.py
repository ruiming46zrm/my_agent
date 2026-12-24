"""通用工具定义、注册和调用参数校验。"""

from dataclasses import dataclass
from typing import Callable, Dict, Optional


@dataclass
class Tool:
    """注册表中的一项工具描述。

    模型看到 description 和 parameters 后决定是否调用工具；handler 是 Python
    函数，只有 Agent 验证工具名称和参数后才会执行。
    """

    description: str
    parameters: Dict[str, object]
    handler: Callable[[Dict[str, object]], str]


class ToolRegistry:
    """保存工具白名单，并提供工具目录和参数校验。"""

    def __init__(self) -> None:
        # 以工具名为键，保证同名工具不会被悄悄覆盖。
        self._tools: Dict[str, Tool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, object],
        handler: Callable[[Dict[str, object]], str],
    ) -> None:
        """注册一项工具，检查基础 schema 后加入白名单。"""
        if not name or not name.isidentifier():
            raise ValueError("工具名称必须是有效的标识符")
        if name in self._tools:
            raise ValueError(f"工具已注册：{name}")

        properties = parameters.get("properties")
        required = parameters.get("required", [])
        if (
            parameters.get("type") != "object"
            or not isinstance(properties, dict)
            or not isinstance(required, list)
        ):
            raise ValueError("工具参数 schema 必须描述 object 及其 properties")

        supported_types = {"string", "integer", "number", "boolean", "object", "array"}
        for parameter_name, schema in properties.items():
            if (
                not isinstance(parameter_name, str)
                or not isinstance(schema, dict)
                or schema.get("type") not in supported_types
            ):
                raise ValueError(f"工具参数 schema 无效：{parameter_name}")
        if any(not isinstance(key, str) or key not in properties for key in required):
            raise ValueError("required 中的参数必须在 properties 中定义")

        self._tools[name] = Tool(description, parameters, handler)

    def get(self, name: str) -> Optional[Tool]:
        """按名称查找工具；不存在时返回 None。"""
        return self._tools.get(name)

    def describe_tools(self) -> Dict[str, Dict[str, object]]:
        """返回可序列化的工具目录，不包含只能在本地执行的 handler。"""
        return {
            name: {
                "description": tool.description,
                "parameters": tool.parameters,
            }
            for name, tool in self._tools.items()
        }

    def validate_arguments(
        self,
        name: str,
        tool: Tool,
        arguments: object,
    ) -> Dict[str, object]:
        """按工具 schema 校验模型返回的字段和值类型。"""
        properties = tool.parameters.get("properties")
        required = tool.parameters.get("required", [])
        if (
            not isinstance(properties, dict)
            or not isinstance(required, list)
            or any(not isinstance(key, str) for key in required)
        ):
            raise RuntimeError(f"工具 {name} 的参数 schema 无效")
        if not isinstance(arguments, dict) or any(
            not isinstance(key, str) for key in arguments
        ):
            raise RuntimeError(f"工具 {name} 的 arguments 必须是 JSON 对象")

        unknown = arguments.keys() - properties.keys()
        if unknown:
            raise RuntimeError(f"工具 {name} 收到未知参数：{', '.join(unknown)}")

        missing = [key for key in required if key not in arguments]
        if missing:
            raise RuntimeError(f"工具 {name} 缺少必填参数：{', '.join(missing)}")

        validated: Dict[str, object] = {}
        for key, value in arguments.items():
            schema = properties.get(key)
            if not isinstance(schema, dict):
                raise RuntimeError(f"工具 {name} 的参数 {key} schema 无效")

            expected_type = schema.get("type")
            if expected_type == "string":
                valid = isinstance(value, str)
            elif expected_type == "integer":
                valid = isinstance(value, int) and not isinstance(value, bool)
            elif expected_type == "number":
                valid = isinstance(value, (int, float)) and not isinstance(value, bool)
            elif expected_type == "boolean":
                valid = isinstance(value, bool)
            elif expected_type == "object":
                valid = isinstance(value, dict)
            elif expected_type == "array":
                valid = isinstance(value, list)
            else:
                valid = False

            if not valid:
                raise RuntimeError(
                    f"工具 {name} 的参数 {key} 类型错误，应为 {expected_type}"
                )
            validated[key] = value
        return validated
