import os  # Python 标准库，在这里用 os.name 判断是否为 Windows。

from agent_core import (
    AgentBudget,         # 管理子 Agent 的请求次数和 Token 消耗。
    BudgetExceeded,      # 捕获执行预算耗尽的异常。
    request_model,       # 向模型发送请求。
    record_response,     # 保存模型回复并提取工具调用块。
    execute_tool_calls,  # 批量执行工具并构建工具结果块。
    extract_text,        # 提取模型回复中的文本内容。
)

from hooks import (
    execute_tool,  # 先检查权限，再执行工具并触发执行后的钩子。
    trigger_hooks,  # 返回结论前检查是否有后续要求。
)
from tools import (
    TOOLS,  # 从主 Agent 的工具定义中筛出子 Agent 可用的部分。
    TOOL_HANDLERS,  # 根据工具名取得对应的执行函数。
    WORKDIR,  # 告诉子 Agent 当前的工作目录。
)


# 子 Agent 只使用这五种基础工具，不能再次委派子任务。
BASE_TOOL_NAMES = ("bash", "read_file", "write_file", "edit_file", "glob")

SUB_TOOLS = []  # 发送给子 Agent 模型的工具定义。
SUB_HANDLERS = {}  # 由程序查找并执行的工具函数，键是工具名。

# 同时登记定义和函数，保证模型看到的工具都有对应的执行入口。
for tool in TOOLS:  # 每次取出一个工具的完整定义。
    name = tool["name"]  # 用名称筛选工具并查找对应的执行函数。
    if name in BASE_TOOL_NAMES:
        SUB_TOOLS.append(tool)
        SUB_HANDLERS[name] = TOOL_HANDLERS[name]

# 根据操作系统选择要告诉子 Agent 的 Shell 语法。
if os.name == "nt":
    SHELL = "cmd.exe"
else:
    SHELL = "/bin/sh"

# 子 Agent 的系统提示词，限定工作目录、命令语法和返回内容。
SUB_SYSTEM = (
    f"你是一个编程助手，当前工作目录是 {WORKDIR}。\n"
    f"执行 Shell 命令时使用 {SHELL} 的语法，文件操作优先使用专用工具。\n"
    "完成交给你的子任务，然后用中文返回简洁的结论。"
)

# 使用子 Agent 专属的工具函数表，执行单个工具调用。
def _execute_subagent_tool(block) -> str:
    return execute_tool(block, SUB_HANDLERS)

# 使用独立的对话历史执行子任务，最多请求模型 30 轮，最后返回文字结论。
def run_subagent(prompt: str, client, model: str) -> str:
    print("[子 Agent] 开始")

    # 子 Agent 拥有独立的上下文。
    messages = [{"role": "user", "content": prompt}]

    # 每次启动子 Agent 时创建独立预算，本次任务的所有轮次共用。
    budget = AgentBudget()

    while True:
        # 请求模型，预算耗尽时结束子任务并向主 Agent 汇报。
        try:
            response = request_model(
                client=client,
                model=model,
                system=SUB_SYSTEM,
                messages=messages,
                tools=SUB_TOOLS,
                max_tokens=8000,
                budget=budget,
            )
        except BudgetExceeded as error:
            print(f"[子 Agent] {error}")
            return f"子 Agent 未给出最终结论。{error}"

        # 保存模型回复，并提取本轮的工具调用。
        tool_calls = record_response(messages, response.content)

        # 如果模型请求了工具，执行工具并将结果交给下一轮模型。
        if tool_calls:
            results = execute_tool_calls(tool_calls, _execute_subagent_tool)

            messages.append({"role": "user", "content": results})
            continue

        # 模型准备结束任务时，检查 Stop 钩子是否有额外要求。
        follow_up = trigger_hooks("Stop", messages)

        if follow_up:
            messages.append({"role": "user", "content": follow_up})
            continue

        # 提取最终回答，返回给主 Agent。
        print("[子 Agent] 结束")
        conclusion = extract_text(response.content)

        if not conclusion:
            return "子 Agent 没有给出文字结论。"

        return conclusion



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
