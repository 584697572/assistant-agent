import ast   # Python 标准库，在这里用来解析写成字符串的 Python 列表。
import json  # Python 标准库，在这里用来把 JSON 字符串解析成 Python 数据。


# 在内存里保存当前待办清单，只有整份新清单都合法时才替换旧清单。
class TodoManager:
    # 创建一个待办管理器，并为它准备一个空的任务列表。
    def __init__(self):
        self.items: list[dict] = []

    # 解析并校验新的待办列表，校验通过后替换旧列表并返回预览。
    def update(self, todos: list | str) -> str:
        if isinstance(todos, str):
            try:
                todos = json.loads(todos)
            except json.JSONDecodeError:
                # 兼容使用单引号的 Python 列表文本，只解析字面量。
                try:
                    todos = ast.literal_eval(todos)
                except (SyntaxError, ValueError) as error:
                    raise ValueError("待办参数必须是列表，或能解析成列表的字符串。") from error

        if not isinstance(todos, list):
            raise ValueError("待办参数必须是列表。")

        if len(todos) > 20:
            raise ValueError("待办列表最多包含 20 项。")

        validated = []
        in_progress_count = 0

        for item_number, todo in enumerate(todos, start=1):
            if not isinstance(todo, dict):
                raise ValueError(f"第 {item_number} 项待办必须是字典。")

            content = str(todo.get("content", "")).strip()
            status = str(todo.get("status", "pending")).lower()

            if not content:
                raise ValueError(f"第 {item_number} 项待办的内容不能为空。")

            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"第 {item_number} 项待办的状态无效：{status}")

            if status == "in_progress":
                in_progress_count += 1

            validated.append({"content": content, "status": status})

        if in_progress_count > 1:
            raise ValueError("同时只能有一项待办处于进行中。")

        self.items = validated
        return self.render()

    # 将任务列表转换成多行文字，并在末尾显示完成进度。
    def render(self) -> str:
        if not self.items:
            return "暂无待办任务。"

        markers = {
            "pending": "[ ]",
            "in_progress": "[>]",
            "completed": "[x]",
        }

        lines = []
        completed_count = 0

        for todo in self.items:
            status = todo["status"]
            content = todo["content"]
            marker = markers[status]

            lines.append(f"{marker} {content}")

            if status == "completed":
                completed_count += 1

        lines.append(f"\n（已完成 {completed_count}/{len(self.items)} 项）")
        return "\n".join(lines)
