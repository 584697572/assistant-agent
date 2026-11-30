import subprocess


TOOLS = [
    {
        "name": "bash",
        "description": "在当前工作目录执行一条 Shell 命令，返回退出码和命令输出。",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "要执行的 Shell 命令。",
                }
            },
            "required": ["command"],
        },
    }
]


# 接收一条 Shell 命令，执行后返回退出码和输出；超时或启动失败时返回错误信息。
def run_bash(command: str) -> str:
    try:
        result = subprocess.run(
            command,
            shell=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return "命令执行超时，最长允许执行 120 秒。"
    except OSError as error:
        return f"命令启动失败：{error}"

    output = result.stdout.strip()[:50000] or "（无输出）"
    return f"退出码：{result.returncode}\n{output}"