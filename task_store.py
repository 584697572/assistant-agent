from dataclasses import asdict, dataclass  # 定义数据类，并把数据类的实例转成字典。

import re  # Python 标准库，用正则表达式检查任务 ID 的格式。
from pathlib import Path  # Python 标准库，用来拼接和检查文件路径。
import json  # Python 标准库，用来把任务数据写入 JSON 文件。
import secrets  # Python 标准库，用来生成随机任务 ID。

TASK_ID_PATTERN = re.compile(r"^task_[0-9a-f]{8}$")

@dataclass
class Task:
    id: str                 #"task_e5f6a7b8"，这条任务自己的 ID
    subject: str            #"编写 API"，任务标题
    description: str        #"实现用户注册接口"，任务详情
    status: str             #"pending"，等待开始
    owner: str | None       #None，还没人认领
    blockedBy: list[str]	#["task_a1b2c3d4"]，里面是「建表」任务的 ID


class TaskStore:
    # 保存任务目录和工作区根目录，供读写时检查路径。
    def __init__(self, directory: Path, workdir: Path) -> None:
        self.directory = directory
        self.workdir = workdir

    # 获取任务目录的实际路径，按需创建目录，并检查它是否在工作区内。
    def _root(self, create: bool = False) -> Path:
        if create:
            self.directory.mkdir(parents=True, exist_ok=True)

        root = self.directory.resolve()
        if not root.is_relative_to(self.workdir.resolve()):
            raise ValueError("任务目录指向了工作区外。")

        return root

    # 根据任务 ID 生成 JSON 文件路径，并确认它实际位于任务目录内。
    def _path(self, task_id: str, create_root: bool = False) -> Path:
        if not isinstance(task_id, str) or not TASK_ID_PATTERN.fullmatch(task_id):
            raise ValueError(f"无效的任务 ID：{task_id!r}")

        root = self._root(create=create_root)
        path = (root / f"{task_id}.json").resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"任务文件指向了任务目录外：{task_id!r}")

        return path

    # 根据任务 ID 检查对应的 JSON 文件是否存在。
    def exists(self, task_id: str) -> bool:
        return self._path(task_id).is_file()

    # 创建一条待认领的任务，写入磁盘并返回任务对象。
    def create(self, subject: str, description: str = "") -> Task:
        subject = subject.strip()
        if not subject:
            raise ValueError("任务标题不能为空。")

        for _ in range(100):
            task = Task(
                id=f"task_{secrets.token_hex(4)}",
                subject=subject,
                description=description,
                status="pending",
                owner=None,
                blockedBy=[],
            )

            try:
                path = self._path(task.id, create_root=True)
                with path.open("x", encoding="utf-8") as handle:
                    json.dump(asdict(task), handle, ensure_ascii=False, indent=2)
                return task
            except FileExistsError:
                continue

        raise RuntimeError("未能生成唯一的任务 ID。")


    # 按 ID 读取任务文件，并校验文件里的 ID 和状态。
    def load(self, task_id: str) -> Task:
        path = self._path(task_id)
        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        task = Task(**data)

        if task.id != task_id:
            raise ValueError(f"任务文件中的 ID 与请求的 ID 不一致：{task_id}")

        if task.status not in ("pending", "in_progress", "completed"):
            raise ValueError(f"无效的任务状态：{task.status}")

        return task


    # 把任务的当前内容写回它自己的 JSON 文件。
    def save(self, task: Task) -> None:
        path = self._path(task.id, create_root=True)
        text = json.dumps(asdict(task), ensure_ascii=False, indent=2)
        path.write_text(text, encoding="utf-8")

    # 读取目录中的所有任务文件，返回 Task 实例列表。
    def list_tasks(self) -> list[Task]:
        if not self.directory.exists():
            return []

        root = self._root()
        tasks = []
        for path in sorted(root.glob("task_*.json")):
            task = self.load(path.stem)
            tasks.append(task)

        return tasks


    # 检查从 task_id 沿着前置依赖能否找到 target_id。
    def _depends_on(self, task_id: str, target_id: str) -> bool:
        pending = [task_id]
        visited = set()

        while pending:
            current = pending.pop()

            if current == target_id:
                return True

            if current in visited:
                continue

            visited.add(current)
            task = self.load(current)
            pending.extend(task.blockedBy)

        return False


    # 检查并添加前置依赖，全部通过后保存任务。
    def update_dependencies(
        self, task_id: str, add_blocked_by: list[str]
    ) -> Task:
        if not isinstance(add_blocked_by, list):
            raise ValueError("要添加的依赖必须是任务 ID 列表。")

        task = self.load(task_id)
        if task.status != "pending" or task.owner is not None:
            raise ValueError("只有尚未被认领的待开始任务才能修改依赖。")

        dependencies = list(dict.fromkeys(add_blocked_by))

        for dependency in dependencies:
            if dependency == task_id:
                raise ValueError("任务不能依赖自己。")

            if not self.exists(dependency):
                raise ValueError(f"前置任务不存在：{dependency}")

            if dependency not in task.blockedBy:
                if self._depends_on(dependency, task_id):
                    raise ValueError(f"添加依赖会形成环：{task_id} -> {dependency}")

        for dependency in dependencies:
            if dependency not in task.blockedBy:
                task.blockedBy.append(dependency)

        self.save(task)
        return task


    # 返回尚未完成或无法读取的前置任务 ID。
    def incomplete_dependencies(self, task: Task) -> list[str]:
        incomplete = []

        for dependency_id in task.blockedBy:
            try:
                dependency = self.load(dependency_id)
            except (FileNotFoundError, ValueError):
                incomplete.append(dependency_id)
                continue

            if dependency.status != "completed":
                incomplete.append(dependency_id)

        return incomplete

    # 按 ID 读取任务，并判断它的前置依赖是否全部满足。
    def can_start(self, task_id: str) -> bool:
        task = self.load(task_id)
        return not self.incomplete_dependencies(task)


        # 认领一条前置依赖已满足的待开始任务，并将状态写回磁盘。
    def claim_task(self, task_id: str, owner: str = "agent") -> str:
        task = self.load(task_id)

        if task.status != "pending":
            return f"任务 {task_id} 当前是 {task.status}，无法认领。"

        dependencies = self.incomplete_dependencies(task)
        if dependencies:
            return f"任务仍被前置任务阻塞：{', '.join(dependencies)}"

        task.owner = owner
        task.status = "in_progress"
        self.save(task)

        print(f"[认领] {task.subject}，负责人：{owner}")
        return f"已认领任务 {task.id}（{task.subject}）。"


    # 完成由当前负责人认领的任务，并报告新解锁的后置任务。
    def complete_task(self, task_id: str, owner: str = "agent") -> str:
        task = self.load(task_id)

        if task.status != "in_progress":
            return f"任务 {task_id} 当前是 {task.status}，无法标记为完成。"

        if task.owner != owner:
            return f"任务 {task_id} 的负责人是 {task.owner}，{owner} 无法完成它。"

        ready_before = set()
        for candidate in self.list_tasks():
            if candidate.status == "pending" and candidate.blockedBy:
                if self.can_start(candidate.id):
                    ready_before.add(candidate.id)

        task.status = "completed"
        self.save(task)

        unblocked = []
        for candidate in self.list_tasks():
            if candidate.status != "pending" or not candidate.blockedBy:
                continue

            if candidate.id in ready_before:
                continue

            if self.can_start(candidate.id):
                unblocked.append(candidate.subject)

        print(f"[完成] {task.subject}")
        message = f"已完成任务 {task.id}（{task.subject}）。"

        if unblocked:
            subjects = ", ".join(unblocked)
            print(f"[解锁] {subjects}")
            message += f"\n新解锁的任务：{subjects}"

        return message