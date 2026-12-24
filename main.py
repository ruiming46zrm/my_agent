"""应用程序入口：组装模型客户端、工具注册表和 Agent。"""

from local_llm_http import LocalLLMClient
from local_llm_tools import SimpleToolAgent
from tool_registry import ToolRegistry
from tools import register_builtin_tools


def create_agent(max_tool_calls: int = 5) -> SimpleToolAgent:
    """创建并配置一个可进行对话和工具调用的 Agent。"""
    # 注册表保存“工具说明 + 参数 schema + 本地 handler”。
    registry = ToolRegistry()
    # 将内置业务工具装入白名单；Agent 本身不需要导入天气实现。
    register_builtin_tools(registry)
    # 创建 Ollama 通信客户端，再把客户端和工具注册表一起交给 Agent。
    # Agent 因而不负责决定具体连接哪个模型服务，也不负责加载哪些业务工具。
    # 开启原始模型 I/O 日志，只写入 logs/llm_io.log，不干扰终端对话。
    # 想临时关闭日志时改为 log_io=False。
    client = LocalLLMClient(log_io=True)
    return SimpleToolAgent(
        client=client,
        registry=registry,
        max_tool_calls=max_tool_calls,
    )


def main() -> None:
    """运行命令行对话循环。"""
    agent = create_agent()
    print("开始对话，输入“退出”结束。")

    while True:
        question = input("你：")
        if question.strip() in {"退出", "exit", "quit"}:
            break
        print(f"助手：{agent.ask(question)}")


if __name__ == "__main__":
    main()
