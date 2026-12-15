# 根据传入的模型、系统提示词、对话历史和工具列表请求模型。
def request_model(
    client,
    model: str,
    system: str,
    messages: list,
    tools: list,
    max_tokens: int,
):
    response = client.messages.create(
        model=model,
        system=system,
        messages=messages,
        tools=tools,
        max_tokens=max_tokens,
    )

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









