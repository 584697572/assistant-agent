import threading  # Python 标准库，用来创建后台线程和线程锁。
from collections.abc import Callable  # Python 标准库，用来标注作为参数传入的函数。
from pathlib import Path  # 用来标注后台命令的工作目录。


# 只有 bash 工具明确传入布尔值 True 时，主 Agent 才启动后台任务。
def should_run_background(tool_name: str, tool_input: dict) -> bool:
    return (
        tool_name == "bash"
        and tool_input.get("run_in_background") is True
    )


# 在独立线程中执行命令，主 Agent 可以稍后按任务编号收取结果。
class BackgroundManager:
    # 保存命令执行函数，并初始化后台任务记录。
    def __init__(self, run_command: Callable[..., tuple[str, int | None]]) -> None:
        self._run_command = run_command
        self.tasks: dict[str, dict] = {}  # 记录每条命令的工作目录和运行状态。
        self.results: dict[str, str] = {}  # 按任务编号保存已结束命令的完整输出。
        self._ready: list[str] = []  # 等待主 Agent 收取的任务编号，成功和失败都入队。
        self._counter = 0  # 为新任务生成递增的编号，例如 bg_0001。
        self._lock = threading.Lock()  # 保护多个线程共同读写的任务记录和队列。

    # 在指定目录执行后台命令，并把结果放进待收集队列。
    def _run(self, task_id: str, command: str, cwd: Path | None) -> None:
        try:
            if cwd is None:
                result, exit_code = self._run_command(command)
            else:
                result, exit_code = self._run_command(command, cwd=cwd)

            if exit_code == 0:
                status = "completed"
            else:
                status = "failed"
        except Exception as error:
            result = f"命令执行失败：{type(error).__name__}：{error}"
            status = "failed"

        with self._lock:
            task = self.tasks.get(task_id)
            if task is None:
                return

            task["status"] = status
            self.results[task_id] = result
            self._ready.append(task_id)

    # 登记后台任务，启动线程，并立即返回后台任务 ID。
    def start(self, block, *, cwd: Path | None = None) -> str:
        if block.name != "bash":
            raise ValueError("只有 bash 命令可以在后台运行。")

        command = block.input.get("command")
        if not isinstance(command, str) or not command.strip():
            raise ValueError("命令不能为空。")

        with self._lock:
            self._counter += 1
            task_id = f"bg_{self._counter:04d}"
            self.tasks[task_id] = {
                "tool_use_id": block.id,
                "command": command,
                "status": "running",
                "cwd": cwd,
            }

        thread = threading.Thread(
            target=self._run,
            args=(task_id, command, cwd),
            daemon=True,
        )

        try:
            thread.start()
        except Exception:
            with self._lock:
                self.tasks.pop(task_id, None)
            raise

        print(f"[后台任务已启动] {task_id}：{command[:60]}")
        return task_id

    # 检查是否还有从指定目录启动的后台命令正在运行。
    def has_running_command_in(self, cwd: Path) -> bool:
        with self._lock:
            for task in self.tasks.values():
                if task["status"] == "running" and task["cwd"] == cwd:
                    return True

        return False

    # 检查是否有已经结束、等待收取结果的后台任务。
    def has_ready_results(self) -> bool:
        with self._lock:
            return bool(self._ready)

    # 取走已经结束的后台任务，返回通知文字列表。
    def collect(self) -> list[str]:
        ready = []

        with self._lock:
            for task_id in self._ready:
                task = self.tasks.pop(task_id, None)
                result = self.results.pop(task_id, "")
                if task is not None:
                    ready.append((task_id, task, result))

            self._ready.clear()

        # 已经取出待收结果，拼接通知时不再占用锁。通知只展示前 500 个字符。
        notifications = []
        for task_id, task, result in ready:
            notifications.append(
                "<task_notification>\n"
                f"  <task_id>{task_id}</task_id>\n"
                f"  <status>{task['status']}</status>\n"
                f"  <command>{task['command']}</command>\n"
                f"  <summary>{result[:500]}</summary>\n"
                "</task_notification>"
            )
            print(f"[已收取后台结果] {task_id}：{task['status']}")

        return notifications


# 收取已结束的后台任务，把通知作为文字块加入消息历史。
def inject_background_results(
    messages: list, manager: BackgroundManager
) -> int:
    notifications = manager.collect()
    if not notifications:
        return 0

    blocks = []
    for notification in notifications:
        blocks.append({"type": "text", "text": notification})

    # 工具结果必须紧跟对应的工具请求，把通知放在已有结果之后。
    if messages and messages[-1].get("role") == "user":
        last_message = messages[-1]
        content = last_message.get("content", "")

        if isinstance(content, list):
            content.extend(blocks)
        else:
            # 普通提问原本是字符串，先把它变成第一个文本块。
            question_block = {"type": "text", "text": str(content)}
            last_message["content"] = [question_block]
            last_message["content"].extend(blocks)
    else:
        messages.append({"role": "user", "content": blocks})

    return len(notifications)
