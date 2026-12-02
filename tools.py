import subprocess
from glob import glob
from pathlib import Path
from todo import TodoManager
from skill_loader import SkillLoader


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
    },
    {
        "name": "read_file",
        "description": "读取项目目录内的 UTF-8 文本文件，返回文件内容。",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "要读取的文件路径，例如 main.py。",
                },
                "limit": {
                    "type": "integer", 
                    "description": "最多返回的行数，省略时返回全文。"
                }
            },
            "required": ["path"],
        },
    },
    {
        "name": "write_file",
        "description": "在项目目录内创建或覆盖 UTF-8 文本文件。",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "要写入的文件路径。"},
                "content": {"type": "string", "description": "要写入文件的完整内容。"},
            },
            "required": ["path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "在项目内的 UTF-8 文本文件中，把第一次出现的指定原文替换成新文字。",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "要修改的文件路径。"},
                "old_text": {"type": "string", "description": "要查找的完整原文。"},
                "new_text": {"type": "string", "description": "用来替换原文的新文字。"},
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
    {
        "name": "glob",
        "description": "按通配符查找项目内的路径，例如 *.py 或 **/*.py。",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "要匹配的相对路径规则。"},
            },
            "required": ["pattern"],
        },
    }, 
    {
        "name": "todo_write",
        "description": "创建或更新当前会话的待办计划。每次提交完整列表。",
        "input_schema": {
            "type": "object",
            "properties": {
                "todos": {
                    "type": "array",
                    "maxItems": 20,
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "minLength": 1},
                            "status": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed"],
                            },
                        },
                        "required": ["content", "status"],
                    },
                },
            },
            "required": ["todos"],
        },
    }, 
    {
        "name": "load_skill",
        "description": "按技能名称加载对应 SKILL.md 的完整内容。",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "要加载的技能名称，例如 code-review。",
                },
            },
            "required": ["name"],
        },
    }, 
    {
        "name": "compact",
        "description": "将较早的对话总结为摘要，释放上下文空间。",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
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

#把 Agent 启动时所在的目录存到 WORKDIR，作为文件工具的起点和路径检查范围
WORKDIR = Path.cwd().resolve()

# 读取项目内的 UTF-8 文本文件，按需返回前几行和剩余行数。
def run_read(path: str, limit: int | None = None) -> str:
    try:
        file_path = (WORKDIR / path).resolve()
        content = file_path.read_text(encoding="utf-8")

        if limit is None or limit <= 0:
            return content

        lines = content.splitlines()
        if len(lines) <= limit:
            return content

        remaining = len(lines) - limit
        shown = lines[:limit]
        shown.append(f"……（还有 {remaining} 行）")
        return "\n".join(shown)
    except (OSError, ValueError) as error:
        return f"读取文件失败：{error}"

# 在项目目录内创建或覆盖 UTF-8 文本文件，返回写入结果。
def run_write(path: str, content: str) -> str:
    try:
        file_path = (WORKDIR / path).resolve()
        file_path.parent.mkdir(parents=True, exist_ok=True)
        written = file_path.write_text(content, encoding="utf-8")
        return f"已向 {path} 写入 {written} 个字符。"
    except (OSError, ValueError) as error:
        return f"写入文件失败：{error}"

# 在项目内的 UTF-8 文本文件中查找原文，只替换第一次出现的位置。
def run_edit(path: str, old_text: str, new_text: str) -> str:
    if not old_text:
        return "修改失败：要查找的原文不能为空。"

    try:
        file_path = (WORKDIR / path).resolve()
        content = file_path.read_text(encoding="utf-8")

        if old_text not in content:
            return f"修改失败：在 {path} 中找不到指定的原文。"

        updated = content.replace(old_text, new_text, 1)
        file_path.write_text(updated, encoding="utf-8")
        return f"已修改 {path}。"
    except (OSError, ValueError) as error:
        return f"修改文件失败：{error}"

# 按通配符查找项目内的路径，去重排序后最多返回 200 条。
def run_glob(pattern: str) -> str:
    try:
        matched_paths = set()

        for match in glob(pattern, root_dir=WORKDIR, recursive=True):
            if (WORKDIR / match).resolve().is_relative_to(WORKDIR):
                matched_paths.add(match)

        matches = sorted(matched_paths)

        shown = matches[:200]
        if len(matches) > 200:
            shown.append("还有更多匹配，请缩小查找范围。")

        return "\n".join(shown) if shown else "没有找到匹配的路径。"
    except Exception as error:
        return f"查找路径失败：{error}"

TODO = TodoManager()

# 更新待办列表，在终端打印进度，并把同一份进度返回给模型。
def run_todo_write(todos: list | str) -> str:
    try:
        output = TODO.update(todos)
    except ValueError as error:
        return f"更新待办失败：{error}"

    print(f"\n当前待办\n{output}")
    return output

SKILLS_DIR = WORKDIR / "skills"
SKILL_LOADER = SkillLoader(SKILLS_DIR)

TOOL_HANDLERS = {
    "bash": run_bash,
    "read_file": run_read,
    "write_file": run_write,
    "edit_file": run_edit,
    "glob": run_glob,
    "todo_write": run_todo_write,
    "load_skill": SKILL_LOADER.load,
}