# Local LLM Agent

一个基于 Ollama 的本地命令行 Agent 示例。项目使用 Python 向 Ollama 发送请求，并通过可注册的工具查询本机时间和天气。

## 功能

- 使用 `requests` 调用 Ollama 的生成接口。
- 支持多轮对话，并通过摘要和关键词召回控制上下文长度。
- 支持一次请求多个工具，以及工具执行后的多轮判断；每轮用户输入最多执行 5 次工具调用。
- 内置本机时间和天气工具。天气支持当前天气、近期预报和历史天气。
- 可选记录模型实际收到的 prompt 和原始文本回复；日志会自动轮转。

## 环境准备

需要 Python 3.9+、[Ollama](https://ollama.com/) 以及可用的 Ollama 模型。

在项目目录中安装 Python 依赖：

```bash
python -m pip install requests
```

下载默认模型并确认 Ollama 服务正在运行：

```bash
ollama pull qwen3:14b
```

默认连接地址为 `http://localhost:11434/api/generate`，默认模型为 `qwen3:14b`。如果要使用其他模型，请修改 `local_llm_http.py` 中的 `URL` 或 `MODEL`。

## 运行

从项目根目录执行：

```bash
python main.py
```

输入问题开始对话；输入 `退出`、`exit` 或 `quit` 结束程序。例如：

```text
你：现在几点了？
你：帮我查询成都和重庆今天的天气，并比较哪个城市更适合出游。
你：查询成都 2026-12-20 的天气。
```

天气查询需要访问 Open-Meteo 网络服务，不需要 API 密钥。默认可查询当前天气、过去 7 天内的数据、历史天气，以及服务支持范围内的未来预报（通常最多约 16 天）。更早的历史日期使用 Open-Meteo 历史天气接口。

## 项目结构

```text
.
├── main.py                    # 应用入口：创建客户端、注册工具并启动命令行
├── local_llm_http.py          # Ollama HTTP 客户端及原始模型 I/O 日志
├── local_llm_tools.py         # 通用 Agent：解析模型请求、校验并调度工具
├── local_llm_conversation.py  # 当前进程内的对话历史、摘要和关键词召回
├── tool_registry.py           # 工具白名单、工具描述和参数类型校验
└── tools/
    ├── __init__.py            # 内置工具的统一注册入口
    ├── time_tool.py           # 本机时间工具
    └── weather_tool.py        # Open-Meteo 天气工具
```

## 工具调用流程

![工具调用流程](assets/tool-call-flow.png)

1. Agent 把可用工具描述和对话上下文发送给模型。
2. 模型以 JSON 返回一个或多个工具调用，或直接返回最终回答。
3. 程序确认工具已注册并校验参数后，才执行对应的 Python 函数。
4. 工具结果交回模型；模型可以继续请求工具，直到给出最终回答或达到调用上限。

模型只负责提出工具调用请求。工具必须显式注册到 `ToolRegistry`，程序不会执行模型生成的代码。

## 添加工具

1. 在 `tools/` 中实现一个接收参数字典并返回字符串的函数，以及一个注册函数。
2. 在 `tools/__init__.py` 的 `register_builtin_tools()` 中调用该注册函数。
3. 根据工具需要，在注册时声明参数 schema；Agent 会校验工具名和参数类型后再执行 handler。

这样可以添加或替换业务工具，而不必把具体业务逻辑放进 `SimpleToolAgent`。

## 对话历史与日志

- 对话历史保存在内存中，程序退出后不会自动保存或恢复。
- 每轮只把用户问题和最终回答加入历史；工具调用 JSON 和工具结果仅用于当前这一轮。
- `main.py` 中通过 `LocalLLMClient(log_io=True)` 开启原始模型 I/O 日志。日志保存在 `logs/llm_io.log`，包含完整 prompt 和模型原始文本回复，可能包含用户输入及对话内容。
- 日志文件达到 2 MB 时轮转，并最多保留 3 个备份。`.gitignore` 已排除日志、Python 缓存和 `.vscode/`。
- 如果不需要记录模型交互，可在 `main.py` 中把 `log_io=True` 改为 `log_io=False`。
