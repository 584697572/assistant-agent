from dataclasses import dataclass  # 自动生成类的初始化方法，方便保存预算配置和统计数据。


# 当 Agent 的执行预算耗尽时抛出该异常。
class BudgetExceeded(Exception):
    pass


# 管理单个 Agent 在本次任务中的执行预算和实际消耗。
@dataclass
class AgentBudget:
    # 预算配置。
    max_requests: int = 50             # 最多允许请求模型的次数。
    max_total_tokens: int | None = None  # 累计 Token 上限，None 表示不限制。

    # 实际消耗。
    requests: int = 0       # 已经发起的模型请求次数。
    input_tokens: int = 0   # 累计输入 Token。
    output_tokens: int = 0  # 累计输出 Token。

    # 请求模型前检查预算，允许请求时增加请求次数。
    def begin_request(self) -> None:
        if self.requests >= self.max_requests:
            raise BudgetExceeded(
                f"已达到 {self.max_requests} 次模型请求上限。"
            )

        total = self.input_tokens + self.output_tokens

        if self.max_total_tokens is not None:
            if total >= self.max_total_tokens:
                raise BudgetExceeded(
                    f"累计使用 {total} 个 Token，已达到预算上限。"
                )

        self.requests += 1

    # 根据模型返回的用量信息，累计本次请求消耗的 Token。
    def record_usage(self, usage) -> None:
        self.input_tokens += usage.input_tokens
        self.input_tokens += usage.cache_read_input_tokens or 0
        self.input_tokens += usage.cache_creation_input_tokens or 0
        self.output_tokens += usage.output_tokens



# 请求模型，在请求前检查执行预算，收到回复后统计 Token 消耗。
def request_model(
    client,
    model: str,
    system: str,
    messages: list,
    tools: list,
    max_tokens: int,
    budget: AgentBudget | None = None,
):
    # 请求前检查预算，并增加请求次数。
    if budget is not None:
        budget.begin_request()

    response = client.messages.create(
        model=model,
        system=system,
        messages=messages,
        tools=tools,
        max_tokens=max_tokens,
    )

    # 请求成功后累计实际消耗的 Token。
    if budget is not None:
        budget.record_usage(response.usage)

    return response



# 根据 API 返回的错误信息，判断是否可能发生了上下文超限。
def is_context_too_long(error: Exception) -> bool:
    error_text = str(error).lower()

    error_markers = (
        "prompt_too_long",
        "prompt is too long",
        "too many tokens",
        "context_length_exceeded",
        "max_context_window",
    )

    for marker in error_markers:
        if marker in error_text:
            return True

    return False



# 将模型回复完整写入对话历史，并返回本轮需要执行的工具调用块。
def record_response(messages: list, content: list) -> list:
    messages.append({
        "role": "assistant",
        "content": content,
    })

    tool_calls = get_tool_calls(content)

    return tool_calls



# 从模型回复中筛选出所有工具调用块，保持原来的调用顺序。
def get_tool_calls(content: list) -> list:
    tool_calls = []

    for block in content:
        if block.type == "tool_use":
            tool_calls.append(block)

    return tool_calls



# 按顺序执行本轮所有工具调用，并将执行结果整理成工具结果块列表。
def execute_tool_calls(tool_calls: list, execute_one) -> list:
    results = []

    for block in tool_calls:
        output = execute_one(block)

        result = make_tool_result(block, output)
        results.append(result)

    return results




# 根据工具调用块的 ID 和实际执行结果，构建对应的工具结果块。
def make_tool_result(block, output: str) -> dict:
    return {
        "type": "tool_result",
        "tool_use_id": block.id,
        "content": output,
    }



# 从模型回复的内容块列表中提取所有文本块，并用换行符连接。
def extract_text(content: list) -> str:
    text_parts = []

    for block in content:
        if block.type == "text":
            text_parts.append(block.text)

    return "\n".join(text_parts)









