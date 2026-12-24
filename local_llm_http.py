from datetime import datetime
import itertools
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

import requests


URL = "http://localhost:11434/api/generate"
MODEL = "qwen3:14b"  # 改成你在 Ollama 中安装的模型名
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUP_COUNT = 3
_REQUEST_IDS = itertools.count(1)


class LocalLLMClient:
    def __init__(
        self,
        url: str = URL,
        model: str = MODEL,
        timeout: int = 120,
        log_io: bool = False,
        log_dir: str = "logs",
    ) -> None:
        self.url = url
        self.model = model
        self.timeout = timeout
        # 日志默认关闭，避免其他使用者在不知情时记录完整 prompt。
        # 应用入口显式开启后，只写入轮转文件，不把长 prompt 打到聊天终端。
        self._io_logger = self._create_io_logger(log_dir) if log_io else None

    def ask(self, prompt: str) -> str:
        # request_id 用来把日志文件里对应的一条输入和输出配对。
        request_id = next(_REQUEST_IDS)
        try:
            response = requests.post(
                self.url,
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
            result = response.json()
        except requests.HTTPError as exc:
            response = exc.response
            status_code = response.status_code if response is not None else "未知"
            detail = response.text if response is not None else str(exc)
            raise RuntimeError(
                f"模型服务返回 HTTP {status_code}: {detail}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"无法连接本地模型服务：{exc}") from exc

        # Ollama HTTP 响应外层还包含 model、done 等字段；这里只记录真正的
        # response 文本，也就是 ask() 实际返回给 Agent 的内容。
        model_text = result["response"]
        io_logger = self._io_logger
        if io_logger is not None:
            self._log_exchange(io_logger, request_id, self.model, prompt, model_text)
        return model_text

    @staticmethod
    def _log_exchange(
        logger: logging.Logger,
        request_id: int,
        model: str,
        prompt: str,
        model_text: str,
    ) -> None:
        """把一次完整模型交互写成一个有边界的日志块。"""
        separator = "=" * 88
        section_separator = "-" * 88
        logger.info(
            "\n%s\n"
            "模型交互 #%04d\n"
            "时间：%s\n"
            "模型：%s\n"
            "%s\n"
            "【发送给模型】\n"
            "%s\n"
            "%s\n"
            "【模型原始返回】\n"
            "%s\n"
            "%s",
            separator,
            request_id,
            datetime.now().astimezone().isoformat(timespec="seconds"),
            model,
            section_separator,
            prompt,
            section_separator,
            model_text,
            separator,
        )

    @staticmethod
    def _create_io_logger(log_dir: str) -> logging.Logger:
        """创建只写轮转文件的原始模型 I/O logger。"""
        # 相对路径固定从本模块所在目录解析，避免从其他目录启动时日志散落。
        directory = Path(log_dir)
        if not directory.is_absolute():
            directory = Path(__file__).resolve().parent / directory
        directory.mkdir(parents=True, exist_ok=True)
        log_path = directory / "llm_io.log"

        # 同一路径只配置一次 logger，避免多次创建 client 后重复打印日志。
        logger_name = "local_llm.io." + str(log_path.resolve()).replace("\\", ".")
        logger = logging.getLogger(logger_name)
        if not logger.handlers:
            logger.setLevel(logging.INFO)
            logger.propagate = False
            formatter = logging.Formatter("%(message)s")

            # 文件达到 2 MB 时轮转，最多保留 3 个备份，避免日志无限增长。
            file_handler = RotatingFileHandler(
                log_path,
                maxBytes=LOG_MAX_BYTES,
                backupCount=LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        return logger
