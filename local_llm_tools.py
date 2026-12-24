"""通用的模型工具调用调度器，不包含具体业务工具实现。"""

import json
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from local_llm_conversation import ConversationManager
from local_llm_http import LocalLLMClient
from tool_registry import Tool, ToolRegistry


class SimpleToolAgent:
    """根据对话上下文选择并调用已注册工具，然后生成最终回答。

    这个类只负责通用流程，不实现天气查询、读文件等具体业务：

    1. 从 ConversationManager 构造包含对话历史的上下文。
    2. 把工具目录和上下文交给模型，要求模型返回 JSON。
    3. 检查模型选中的工具是否在 ToolRegistry 白名单中。
    4. 检查参数后，通过注册的 handler 执行工具。
    5. 把工具结果交给模型生成面向用户的回答。
    6. 只把用户问题和最终回答记入对话历史。

    模型只能提出“调用哪个工具”的请求，Python 程序才拥有实际执行权。
    """

    def __init__(
        self,
        client: Optional[LocalLLMClient] = None,
        registry: Optional[ToolRegistry] = None,
        recent_turns: int = 6,
        recall_turns: int = 2,
        max_tool_calls: int = 10,
    ) -> None:
        """创建通用 Agent。

        Args:
            client: 负责向 Ollama 发送 prompt 的客户端。可注入模拟客户端测试。
            registry: 工具注册表。具体工具由应用入口或其他装配代码注册。
            recent_turns: 上下文中近期问答及摘要批次的轮数设置。
            recall_turns: 每轮最多从较早归档中检索的问答数量。
            max_tool_calls: 一次用户提问最多实际执行的工具数量，包含批量调用。
        """
        if max_tool_calls < 1:
            raise ValueError("max_tool_calls 必须大于 0")

        # 模型通信与工具调度分开：client 只负责请求模型，不知道工具业务。
        self._client = client if client is not None else LocalLLMClient()

        # 未传注册表时使用空注册表。这样核心类不会隐式加载天气等业务工具；
        # 应用启动时应显式创建注册表并注册需要使用的工具。
        self._registry = registry if registry is not None else ToolRegistry()

        # 上下文管理器和 Agent 共用同一模型客户端。
        # 它负责保存完整问答、摘要较早历史并按需检索归档。
        self._conversation = ConversationManager(
            client=self._client,
            recent_turns=recent_turns,
            recall_turns=recall_turns,
        )
        # 这限制的是一轮用户问题中实际执行的工具总数，而不是模型请求次数。
        self._max_tool_calls = max_tool_calls

    def ask(self, question: str) -> str:
        """回答一个用户问题，并在模型需要时循环调用工具。

        每一轮模型可以提出一个或多个工具调用。程序执行并返回结果后，
        再询问模型是否还要调用工具；如果不需要，模型就给出最终答案。
        每轮调用总数受 max_tool_calls 限制。
        """
        # 组装当前上下文，但暂时不写入历史。build_prompt 内部会在需要时
        # 压缩旧对话；当前问题只作为本轮 prompt 的一部分。
        context_prompt = self._conversation.build_prompt(
            question,
            include_assistant_prefix=False,
        )

        # tool_results 是本轮临时工作记录，不进入跨轮对话历史。
        # 每个元素对应一次真实执行的工具调用及其结果。
        tool_results: List[Dict[str, object]] = []
        calls_executed = 0

        # 一轮循环代表一次“模型决策”：模型可以继续请求工具，也可以结束并回答。
        while calls_executed < self._max_tool_calls:
            remaining_calls = self._max_tool_calls - calls_executed
            selection_prompt = self._build_tool_prompt(
                context_prompt,
                tool_results,
                remaining_calls,
            )
            raw_response = self._client.ask(selection_prompt)
            tool_calls, direct_answer = self._parse_tool_request(raw_response)

            if not tool_calls:
                # 空列表表示模型认为已经有足够信息；此时它必须给出最终回答。
                if direct_answer is None:
                    raise RuntimeError("模型返回的最终回答格式无效")
                answer = direct_answer
                self._conversation.record_turn(question, answer)
                return answer

            # 整批检查剩余额度后才执行，避免只执行部分批次却误导模型认为
            # 所有请求都完成了。Prompt 会告诉模型剩余数；超过上限时显式报错。
            if len(tool_calls) > remaining_calls:
                raise RuntimeError(
                    f"模型一次请求了 {len(tool_calls)} 个工具，"
                    f"但本轮最多还允许执行 {remaining_calls} 个。"
                    "请增大 max_tool_calls 后重试。"
                )

            # 先校验这一批中的所有工具和参数，再执行其中任何一个。
            # 这样批次后面的错误调用不会导致前面的工具已经产生副作用。
            validated_calls: List[Tuple[str, Tool, Dict[str, object]]] = []
            for tool_name, raw_arguments in tool_calls:
                # 只从已注册工具表中取 handler；不执行模型生成的代码或函数名。
                tool = self._registry.get(tool_name)
                if tool is None:
                    raise RuntimeError(f"模型请求了不支持的工具：{tool_name}")

                # 对模型给出的 JSON 参数进行 schema 校验，然后才执行本地函数。
                arguments = self._registry.validate_arguments(
                    tool_name,
                    tool,
                    raw_arguments,
                )
                validated_calls.append((tool_name, tool, arguments))

            # 批次中的调用相互独立，按顺序执行。批次完成后再向模型报告全部结果，
            # 下一轮由模型判断是否还需要其他工具。
            for tool_name, tool, arguments in validated_calls:
                result = tool.handler(arguments)

                # 保存调用名、参数和返回值，供下一次模型决策及最终回答参考。
                tool_results.append({
                    "tool": tool_name,
                    "arguments": arguments,
                    "result": result,
                })
                calls_executed += 1

        # 已达到调用上限。不能再进行工具选择循环，但仍让模型根据已获得结果
        # 尝试回答；提示它说明信息不足，不要假装执行了未运行的工具。
        answer = self._client.ask(
            self._build_final_prompt(context_prompt, tool_results)
        )
        self._conversation.record_turn(question, answer)
        return answer

    def clear_history(self) -> None:
        """清除摘要、近期对话和归档，但不删除已注册工具。"""
        self._conversation.clear_history()

    def _build_tool_prompt(
        self,
        context_prompt: str,
        tool_results: List[Dict[str, object]],
        remaining_calls: int,
    ) -> str:
        """构造下一轮工具决策 prompt，并附带此前已执行的结果。"""
        # describe_tools 只输出模型需要知道的信息，不暴露 Python handler。
        # 每次动态生成目录，所以启动后新增到注册表的工具也能被模型发现。
        tool_catalog = self._registry.describe_tools()
        catalog_json = json.dumps(tool_catalog, ensure_ascii=False)
        results_json = json.dumps(tool_results, ensure_ascii=False)

        return (
            "你是一个工具调用 Agent。根据对话上下文和已执行工具结果，"
            "决定继续调用工具或回答用户。\n"
            f"当前日期（运行程序的本机日期）："
            f"{datetime.now().astimezone().date().isoformat()}\n"
            "如果问题使用“今天、明天、后天”等相对日期，请按当前日期换算，"
            "并在工具的 date 参数中使用 YYYY-MM-DD 格式。\n"
            f"可用工具及参数：{catalog_json}\n"
            f"本轮最多还可调用 {remaining_calls} 次工具；不要超出此数量。\n"
            f"本轮已执行工具及结果：{results_json}\n"
            "请严格只输出合法 JSON，不要添加 Markdown 或额外解释。\n"
            '需要工具时使用：{"tool_calls":[{"tool":"工具名称","arguments":{"参数名":"参数值"}}]}\n'
            '可在 tool_calls 数组中放入多个互相独立的调用。\n'
            '不需要更多工具时使用：{"tool_calls":[],"answer":"最终回答"}\n'
            "下面是对话历史和用户当前问题：\n"
            f"{context_prompt}"
        )

    @staticmethod
    def _build_final_prompt(
        context_prompt: str,
        tool_results: List[Dict[str, object]],
    ) -> str:
        """工具调用额度用完后，要求模型仅依据已有结果生成最终答复。"""
        results_json = json.dumps(tool_results, ensure_ascii=False)
        return (
            "本轮可用工具调用次数已经达到上限，不要请求或声称执行其他工具。\n"
            "请只依据对话上下文和已经执行的工具结果回答；如果信息不够，"
            "明确说明无法完成完整判断，不要编造缺失结果。\n"
            f"对话上下文：\n{context_prompt}\n"
            f"本轮工具结果（JSON 数据）：{results_json}"
        )

    @staticmethod
    def _parse_tool_request(
        text: str,
    ) -> Tuple[List[Tuple[str, object]], Optional[str]]:
        """解析模型返回的 JSON，并确认它符合多工具调用协议。

        合法结构是：
            {"tool_calls": [{"tool": "工具名", "arguments": {...}}]}
        或：
            {"tool_calls": [], "answer": "最终回答"}

        工具是否注册、参数是否符合 schema，在 ask() 执行 handler 前另行验证。
        """
        try:
            result = json.loads(text)
        except json.JSONDecodeError as exc:
            # 不从 Markdown 代码块或随意文本中猜测提取 JSON，格式错误就显式失败。
            raise RuntimeError(f"模型未返回合法 JSON：{text}") from exc

        if not isinstance(result, dict):
            raise RuntimeError("模型返回的工具请求格式无效")
        raw_calls = result.get("tool_calls")
        if not isinstance(raw_calls, list):
            raise RuntimeError("模型返回的工具请求格式无效：tool_calls 必须是数组")

        tool_calls: List[Tuple[str, object]] = []
        for call in raw_calls:
            if (
                not isinstance(call, dict)
                or not isinstance(call.get("tool"), str)
                or "arguments" not in call
            ):
                raise RuntimeError("tool_calls 中的调用必须包含 tool 和 arguments")
            tool_calls.append((call["tool"], call["arguments"]))

        answer = result.get("answer")
        if not tool_calls and not isinstance(answer, str):
            raise RuntimeError("没有工具调用时，模型必须返回字符串 answer")
        if tool_calls and answer is not None:
            raise RuntimeError("包含工具调用时，不应同时返回 answer")
        return tool_calls, answer if isinstance(answer, str) else None
