import os  # Python 标准库，在这里用 os.name 判断是否为 Windows。

from hooks import execute_tool, trigger_hooks
from tools import TOOLS, TOOL_HANDLERS, WORKDIR


BASE_TOOL_NAMES = ("bash", "read_file", "write_file", "edit_file", "glob")

SUB_TOOLS = []
SUB_HANDLERS = {}

for tool in TOOLS:
    name = tool["name"]
    if name in BASE_TOOL_NAMES:
        SUB_TOOLS.append(tool)
        SUB_HANDLERS[name] = TOOL_HANDLERS[name]

SHELL = "cmd.exe" if os.name == "nt" else "/bin/sh"

SUB_SYSTEM = (
    f"你是一个编程助手，当前工作目录是 {WORKDIR}。\n"
    f"执行 Shell 命令时使用 {SHELL} 的语法，文件操作优先使用专用工具。\n"
    "完成交给你的子任务，然后用中文返回简洁的结论。"
)

# 从模型回复中提取所有 text 块，并把它们用换行连接起来。
def extract_text(content) -> str:
    if not isinstance(content, list):
        return str(content)

    text_parts = []

    for block in content:
        block_type = getattr(block, "type", None)

        if block_type == "text":
            text = getattr(block, "text", "")
            text_parts.append(text)

    return "\n".join(text_parts) 

# 用独立的消息历史执行子任务，最多请求模型 30 轮，最后返回文字结论。
def run_subagent(prompt: str, client, model: str) -> str:
    print("[子 Agent] 开始")
    messages = [{"role": "user", "content": prompt}]

    for _ in range(30):
        response = client.messages.create(
            model=model,
            system=SUB_SYSTEM,
            messages=messages,
            tools=SUB_TOOLS,
            max_tokens=8000,
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = []
        for block in response.content:
            if block.type == "tool_use":
                tool_calls.append(block)

        if not tool_calls:
            follow_up = trigger_hooks("Stop", messages)
            if follow_up:
                messages.append({"role": "user", "content": follow_up})
                continue

            print("[子 Agent] 结束")
            return extract_text(response.content) or "子 Agent 没有给出文字结论。"

        results = []
        for block in tool_calls:
            output = execute_tool(block, SUB_HANDLERS)

            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })

        messages.append({"role": "user", "content": results})

    print("[子 Agent] 已达到轮数上限")
    return "子 Agent 在 30 轮内没有给出最终回答。"

# 告诉主 Agent 如何把一项子任务交给子 Agent。
TASK_TOOL = {
    "name": "task",
    "description": "用独立的对话历史执行一项子任务，并返回最终文字结论。",
    "input_schema": {
        "type": "object",
        "properties": {
            "prompt": {
                "type": "string",
                "minLength": 1,
                "description": "交给子 Agent 的完整任务说明，写清目标和需要返回的结论。",
            },
        },
        "required": ["prompt"],
    },
}