import re  # 匹配需要用户确认的 Shell 命令。
import threading  # 判断当前线程能否通过终端询问用户。

from tools import WORKDIR  # 判断文件工具的目标路径是否超出项目范围。
import mcp_tools  # 查询本轮 MCP 工具使用的权限规则。

# 命令中只要包含任意一个禁止片段就直接拒绝，不再询问用户。
DENY_LIST = [
    "rm -rf /",    # 从根目录开始递归删除。
    "sudo",        # 以其他用户身份执行命令，通常是管理员。
    "shutdown",    # 请求系统关机。
    "reboot",      # 重启系统。
    "mkfs",        # 创建文件系统。
    "dd if=",      # 指定原始数据复制的输入来源。
    "> /dev/sda",  # 把命令输出写入磁盘设备。
]

# 匹配命令开头或命令分隔符后面的 rm 和 del，忽略大小写。
DESTRUCTIVE_COMMAND_WORD = re.compile(
    r"(?i)(?:^|[;&|()\n])\s*(?:rm|del)(?=\s|$|[;&|()])"
)


# 检查命令是否包含直接禁止的片段，命中时返回拒绝原因。
def check_deny_list(command: str) -> str | None:
    for fragment in DENY_LIST:
        if fragment in command:
            return f"命令被拒绝：包含禁止的片段「{fragment}」。"

    return None


# 检查文件工具传入的路径是否指向项目目录外。
def is_outside_workspace(args: dict) -> bool:
    path = args.get("path", "")
    target = (WORKDIR / path).resolve()
    return not target.is_relative_to(WORKDIR)


# 检查 Shell 命令是否命中需要用户确认的规则。
def needs_bash_approval(args: dict) -> bool:
    command = args.get("command", "")

    if DESTRUCTIVE_COMMAND_WORD.search(command):
        return True

    for fragment in ("rm ", "> /etc/", "chmod 777"):
        if fragment in command:
            return True

    return False


# 每条规则指定适用的工具、检查函数和询问用户时显示的原因。
PERMISSION_RULES = [
    {
        "tools": ["read_file", "write_file", "edit_file"],
        "check": is_outside_workspace,
        "message": "文件路径超出了项目目录。",
    },
    {
        "tools": ["bash"],
        "check": needs_bash_approval,
        "message": "这条 Shell 命令可能有破坏性。",
    },
]


# 查找适用于当前工具的规则，命中时返回需要确认的理由。
def check_rules(tool_name: str, args: dict) -> str | None:
    for rule in PERMISSION_RULES:
        if tool_name in rule["tools"]:
            check_function = rule["check"]
            matched = check_function(args)

            if matched:
                return rule["message"]

    return None


# 显示工具、参数和确认理由，用户输入 y 或 yes 时放行。
def ask_user(tool_name: str, args: dict, reason: str) -> bool:
    # 终端输入由主线程读取，后台线程不能同时等待用户回答。
    if threading.current_thread() is not threading.main_thread():
        print(f"[权限] 后台任务无法请求交互确认，已拒绝 {tool_name}：{reason}")
        return False

    print(f"\n需要确认：{reason}")
    print(f"工具：{tool_name}")
    print(f"参数：{args}")

    choice = input("是否允许？[y/N] ").strip().lower()
    return choice in ("y", "yes")


# 分别处理 MCP 的权限策略、Shell 的禁止项和需要询问用户的普通工具规则。
def check_permission(block) -> bool:
    if block.name.startswith("mcp__"):
        policy = mcp_tools.mcp_tool_policies.get(block.name, "confirm")
        if policy == "allow":
            return True

        return ask_user(block.name, block.input, "此 MCP 工具需要用户确认。")

    if block.name == "bash":
        command = block.input.get("command", "")
        reason = check_deny_list(command)
        if reason is not None:
            print(reason)
            return False

    reason = check_rules(block.name, block.input)
    if reason is not None:
        return ask_user(block.name, block.input, reason)

    return True
