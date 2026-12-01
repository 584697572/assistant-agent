from permission import check_permission
from tools import WORKDIR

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
    for callback in HOOKS[event]:
        result = callback(*args)
        if result is not None:
            return result

    return None

# 检查权限、执行指定工具，并触发工具执行后的钩子。
def execute_tool(block, handlers: dict) -> str:
    blocked = trigger_hooks("PreToolUse", block)
    if blocked:
        return str(blocked)

    handler = handlers.get(block.name)

    try:
        if handler is None:
            output = f"未知工具：{block.name}"
        else:
            output = handler(**block.input)
    except Exception as error:
        output = f"工具执行失败：{error}"

    trigger_hooks("PostToolUse", block, output)
    return str(output)

# 调用 s03 的权限检查，允许时返回 None，拒绝时返回提示文字。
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

# 当前问题即将处理完时，统计并打印整个会话里的工具结果数量。
def summary_hook(messages: list) -> None:
    tool_count = 0

    for message in messages:
        content = message.get("content")

        if not isinstance(content, list):
            continue

        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "tool_result":
                    tool_count += 1

    print(f"[钩子] 本次会话累计记录了 {tool_count} 条工具结果。")
    return None

register_hook("PreToolUse", permission_hook)
register_hook("PreToolUse", log_hook)
register_hook("PostToolUse", large_output_hook)
register_hook("UserPromptSubmit", context_inject_hook)
register_hook("Stop", summary_hook)