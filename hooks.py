from permission import check_permission  # 执行工具前判断是否允许本次操作。
from tools import WORKDIR  # 用户提交问题时显示项目根目录。

# 每个事件名对应一个列表，列表里存放该事件触发时要执行的函数。
HOOKS = {
    "UserPromptSubmit": [],
    "PreToolUse": [],
    "PostToolUse": [],
    "Stop": [],
}


# 把一个回调函数登记到指定事件的列表中。
def register_hook(event: str, callback):
    HOOKS[event].append(callback)


# 按登记顺序调用该事件的回调，第一个非 None 的结果会提前返回。
def trigger_hooks(event: str, *args):
    # 同一个事件的每个回调都收到这一整组参数。
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result

    return None


# 检查单个工具的权限，调用对应的处理函数，并触发执行后的钩子。
def execute_tool(block, handlers: dict, *, call_handler=None) -> str:
    # 权限未通过时直接返回原因，不执行工具。
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        return str(blocked)

    # 从当前 Agent 可用的工具中查找处理函数。
    handler = handlers.get(block.name)

    try:
        if handler is None:
            output = f"未知工具：{block.name}"

        elif call_handler is None:
            # 默认使用模型提供的参数调用工具。
            output = handler(**block.input)

        else:
            # 由调用方决定如何执行已找到的工具，例如指定工作目录。
            output = call_handler(block, handler)

    except Exception as error:
        output = f"工具执行失败：{error}"

    trigger_hooks("PostToolUse", block, output)

    return str(output)


# 检查本次工具调用的权限，放行时返回 None，拒绝时返回给模型的提示文字。
def permission_hook(block) -> str | None:
    allowed = check_permission(block)
    if allowed:
        return None

    return "权限检查未通过，工具未执行。"


# 打印工具名和参数预览，返回 None 让后续钩子可以继续执行。
def log_hook(block) -> None:
    values = list(block.input.values())
    preview = str(values[:2])[:60]
    print(f"[钩子] 工具:{block.name}参数:({preview})")
    return None


# 检查工具输出的长度，超过 10 万个字符时打印提醒。
def large_output_hook(block, output) -> None:
    output_text = str(output)
    output_length = len(output_text)

    if output_length > 100_000:
        print(f"[钩子] {block.name} 返回了 {output_length} 个字符，输出较长。")

    return None


# 用户提交问题后，在终端打印当前工作目录。
def context_inject_hook(_query: str) -> None:
    print(f"[钩子] 当前工作目录：{WORKDIR}")
    return None


# 在结束前统计当前历史中仍然保留的工具结果，已归档的结果不在统计范围内。
def summary_hook(messages: list) -> None:
    tool_count = 0

    for message in messages:
        content = message.get("content")

        if not isinstance(content, list):
            continue

        for block in content:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_result":
                tool_count += 1

    print(f"[钩子] 本次会话累计记录了 {tool_count} 条工具结果。")
    return None


# 先检查权限。拒绝时 trigger_hooks 会立即返回，后面的日志钩子不会执行。
register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("UserPromptSubmit", context_inject_hook)
register_hook("Stop", summary_hook)
