import re
from typing import List, Optional, Set, Tuple

from local_llm_http import LocalLLMClient


class ConversationManager:
    """保存对话历史，并为模型请求组装长度受控的上下文。

    历史分成三部分：
    - _recent：最近的问答，每次都直接提供给模型。
    - _summary：较早对话的压缩摘要，保留重要事实和决定。
    - _archive：被压缩过的原始问答，只在关键词匹配时挑少量内容回忆。

    本类负责上下文与历史，不负责工具的选择或执行。
    """

    def __init__(
        self,
        client: Optional[LocalLLMClient] = None,
        recent_turns: int = 6,
        recall_turns: int = 2,
    ) -> None:
        """初始化上下文管理器。

        Args:
            client: 模型客户端；未提供时创建默认 Ollama 客户端。
            recent_turns: 每批压缩的轮数，也是近期历史保留的轮数。
            recall_turns: 每次最多从归档中找回的相关问答轮数。
        """
        if recent_turns < 1:
            raise ValueError("recent_turns 必须大于 0")
        if recall_turns < 0:
            raise ValueError("recall_turns 不能小于 0")

        self._client = client if client is not None else LocalLLMClient()
        # 近期积累到两批时，压缩最旧的一批，保留后一批。
        self._recent_limit = recent_turns
        # 旧对话检索数量上限。
        self._recall_limit = recall_turns
        # 以下三项构成当前会话的内存状态；程序重启后不会自动保留。
        self._summary = ""
        self._archive: List[Tuple[str, str]] = []
        self._recent: List[Tuple[str, str]] = []

    def ask(self, user_message: str) -> str:
        """带上下文请求模型，并在成功后保存这一轮问答。"""
        prompt = self.build_prompt(user_message)
        answer = self._client.ask(prompt)
        self.record_turn(user_message, answer)
        return answer

    def build_prompt(
        self,
        user_message: str,
        include_assistant_prefix: bool = True,
    ) -> str:
        """组装上下文，但不把当前输入写进历史。

        工具 Agent 会先调用此方法询问模型要不要调用工具。那次响应通常是
        内部 JSON，不是最终回答，所以由调用方在整个流程成功后再记录问答。

        Args:
            user_message: 本轮用户输入。
            include_assistant_prefix: 是否在末尾添加“助手：”，提示模型开始回答。
                工具选择提示会把格式要求放在上下文之后，因此需要关闭此前缀。
        """
        # 在生成上下文前压缩，防止旧的近期历史持续增长。
        self._compact_if_needed()
        return self._build_prompt(user_message, include_assistant_prefix)

    def record_turn(self, user_message: str, assistant_message: str) -> None:
        """保存一轮完整的用户输入和助手最终回答。

        工具选择 JSON、工具执行结果和摘要请求是程序内部步骤，不应记录成
        用户与助手的对话；工具 Agent 只在最终回答成功后调用本方法。
        """
        self._recent.append((user_message, assistant_message))

    def clear_history(self) -> None:
        """清空当前会话的摘要、近期记录和归档记录。"""
        # 清空所有三种记忆后，下次提问将作为全新会话处理。
        self._summary = ""
        self._archive.clear()
        self._recent.clear()

    def _compact_if_needed(self) -> None:
        """近期历史达到两批时，摘要最旧一批并将其移入归档。"""
        # 还没积累到两批时，不压缩；达到阈值后仍留一批作为近期上下文。
        if len(self._recent) < self._recent_limit * 2:
            return

        # 取最早的 recent_limit 轮作为本次摘要输入。
        old_turns = self._recent[:self._recent_limit]
        old_text = "\n".join(
            f"用户：{user}\n助手：{answer}" for user, answer in old_turns
        )
        # 将旧摘要与新增旧对话合并，减少多次摘要后遗漏早期事实的机会。
        prompt = (
            "请把旧摘要和新增对话合并成不超过300字的摘要，保留重要事实、"
            "偏好和决定，不要补充不存在的信息。\n"
            f"旧摘要：{self._summary or '无'}\n新增对话：\n{old_text}"
        )
        # 先请求模型生成摘要；若请求失败，后面的记录移动操作不会执行，
        # 原对话仍保留在 _recent 中，可在后续请求时再次尝试压缩。
        self._summary = self._client.ask(prompt)[:1200].strip()
        # 保存原始问答供之后关键词召回，但不在每个 prompt 中发送全部归档。
        self._archive.extend(old_turns)
        # 丢弃已摘要的一批；另一批最近对话继续完整保留。
        self._recent = self._recent[self._recent_limit:]

    def _build_prompt(
        self,
        user_message: str,
        include_assistant_prefix: bool,
    ) -> str:
        """按“摘要、相关归档、近期问答、当前问题”顺序组装 prompt。"""
        prompt_parts = ["请结合对话上下文回答用户最新的问题。"]
        if self._summary:
            prompt_parts.append(f"较早对话摘要：\n{self._summary}")

        # 为当前问题提取关键词，并和归档中问、答两部分的词项分别比较。
        # 比较回答内容也很重要：用户可能在后来询问助手先前给出的事实。
        query_terms = self._terms(user_message)
        recalled = sorted(
            (
                (
                    len(query_terms & (self._terms(user) | self._terms(answer))),
                    (user, answer),
                )
                for user, answer in reversed(self._archive)
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        remaining = self._recall_limit
        for score, (user, answer) in recalled:
            # 词项没有交集代表相关性为零，不注入无关记录；超过数量上限则停止。
            if score <= 0 or remaining <= 0:
                break
            prompt_parts.append(f"相关旧对话：\n用户：{user}\n助手：{answer}")
            remaining -= 1

        # 近期对话按时间顺序完整添加，帮助模型理解最近几轮的指代关系。
        for user, answer in self._recent:
            prompt_parts.extend([f"用户：{user}", f"助手：{answer}"])
        prompt_parts.append(f"用户：{user_message}")
        # 普通回答需要这个前缀；工具 Agent 关闭它，以便在上下文后追加 JSON 协议。
        if include_assistant_prefix:
            prompt_parts.append("助手：")
        return "\n".join(prompt_parts)

    @staticmethod
    def _terms(text: str) -> Set[str]:
        """提取轻量检索词，不使用额外分词器或向量数据库。

        英文和数字连续片段作为一个词；连续中文切成步长为一的相邻双字。
        例如“上海天气”会产生“上海”“海天”“天气”。这是关键词匹配，
        不会理解同义词或句子的语义。
        """
        terms: Set[str] = set()
        for chunk in re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]+", text.lower()):
            if chunk.isascii():
                terms.add(chunk)
            else:
                # 使用重叠双字，提高简单检索时中文关键词的匹配概率。
                terms.update(chunk[index:index + 2] for index in range(len(chunk) - 1))
        return terms
