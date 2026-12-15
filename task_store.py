import json  # 在任务字典和磁盘上的 JSON 文本之间转换。
import os  # 选择当前系统的加锁方式，取得进程编号并替换任务文件。
import re  # 校验任务编号的格式。
import secrets  # 生成随机的任务编号。
import threading  # 保护线程之间共享的任务记录，并取得当前线程编号。
from collections.abc import Generator  # 标注使用 yield 暂停和恢复的加锁函数。
from contextlib import contextmanager  # 让加锁函数支持 with，退出时自动执行解锁代码。
from dataclasses import (
    asdict,  # 把 Task 对象转成可写入 JSON 的字典。
    dataclass,  # 根据任务字段自动生成初始化方法。
)
from pathlib import Path  # 拼接、检查并读写任务文件。

if os.name == "nt":
    import msvcrt  # 在 Windows 中锁定和释放文件的指定字节。
else:
    import fcntl  # 在 Unix 系统中对文件加锁和解锁。

from worktree import (
    create_git_worktree,  # 创建独立工作目录和对应分支。
    registered_worktree_path,  # 核对 Git 登记的路径和当前分支。
    remove_git_worktree,  # 移除工作目录并保留分支。
    worktree_path,  # 根据名称计算工作目录的实际路径。
)


# 任务编号由 task_ 和八位小写十六进制字符组成，用于校验输入和定位任务文件。
TASK_ID_PATTERN = re.compile(r"^task_[0-9a-f]{8}$")


# 一条任务对应一个 JSON 文件，字段名与文件中的键名保持一致。
@dataclass
class Task:
    id: str  # 任务编号，也是 JSON 文件名去掉后缀后的部分。
    subject: str  # 在任务列表里显示的简短标题。
    description: str  # 交给执行者的详细要求。
    status: str  # pending 等待认领，in_progress 执行中，completed 已完成。
    owner: str | None  # 负责人的名字，未认领时为 None。
    blockedBy: list[str]  # 必须先完成的任务编号列表。
    worktree: str | None = None  # 绑定的 Git 工作目录名称，没有绑定时使用项目根目录。


# 读写共享任务板，检查依赖，管理任务认领和工作目录。
class TaskStore:
    # 记录任务文件的位置，并准备线程锁和当前进程的任务分配记录。
    def __init__(self, directory: Path, workdir: Path) -> None:
        self.directory = directory
        self.workdir = workdir
        self._lock = threading.RLock()  # 同一个线程可以在认领任务时再调用读取、保存方法。
        # 以下两张表只保留在当前进程。任务状态和负责人另外保存在磁盘的 JSON 中。
        self._assignment_versions: dict[str, int] = {}  # 每次成功认领后递增，供计划审批核对。
        self._assignments: dict[str, tuple[str, Path]] = {}  # 负责人对应的任务 ID 和工作目录。
        self._file_lock_held = False  # 记录外层任务操作是否已经拿到文件锁。

    # 任务分配变动后，将负责人的版本号加一。
    def _advance_assignment_version(self, owner: str) -> None:
        version = self._assignment_versions.get(owner, 0)
        self._assignment_versions[owner] = version + 1

    # 获取任务目录的实际路径，按需创建目录，并检查它是否在工作区内。
    def _root(self, create: bool = False) -> Path:
        if create:
            self.directory.mkdir(parents=True, exist_ok=True)

        root = self.directory.resolve()
        if not root.is_relative_to(self.workdir.resolve()):
            raise ValueError("任务目录指向了工作区外。")

        return root

    # 先让当前进程的线程排队，再通过 .lock 文件与其他使用同一任务板的进程协调。
    @contextmanager
    def _task_write_lock(self) -> Generator[None, None, None]:
        with self._lock:
            # 例如认领任务时还会调用 load 和 save，内层方法复用外层已取得的文件锁。
            if self._file_lock_held:
                yield
                return

            # 所有任务共用一个锁文件。Windows 约定锁第一个字节，Unix 锁整个文件。
            lock_path = self._root(create=True) / ".lock"
            with lock_path.open("a+b") as handle:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX)

                self._file_lock_held = True
                try:
                    # 在这里执行调用方 with 里面的代码，结束或报错后都要解锁。
                    yield
                finally:
                    self._file_lock_held = False
                    if os.name == "nt":
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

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
        with self._task_write_lock():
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
                    # 模式 x 只创建新文件。编号碰巧重复时重新生成，原任务不会被覆盖。
                    with path.open("x", encoding="utf-8") as handle:
                        json.dump(asdict(task), handle, ensure_ascii=False, indent=2)
                    return task
                except FileExistsError:
                    continue

            raise RuntimeError("未能生成唯一的任务 ID。")

    # 按 ID 读取任务文件，并校验文件里的 ID 和状态。
    def load(self, task_id: str) -> Task:
        with self._task_write_lock():
            path = self._path(task_id)
            text = path.read_text(encoding="utf-8")
            data = json.loads(text)
            # JSON 字段名与 Task 的构造参数同名，旧文件缺少 worktree 时沿用默认值。
            task = Task(**data)

            if task.id != task_id:
                raise ValueError(f"任务文件中的 ID 与请求的 ID 不一致：{task_id}")

            if task.status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"无效的任务状态：{task.status}")

            return task

    # 先把任务写入临时文件，写完后再替换正式文件。
    def save(self, task: Task) -> None:
        with self._task_write_lock():
            path = self._path(task.id, create_root=True)
            temporary = path.with_name(
                f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )

            try:
                text = json.dumps(asdict(task), ensure_ascii=False, indent=2)
                temporary.write_text(text, encoding="utf-8")
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)

    # 在同一把锁内读取所有任务文件，返回 Task 实例列表。
    def list_tasks(self) -> list[Task]:
        if not self.directory.exists():
            return []

        with self._task_write_lock():
            root = self._root()
            tasks = []
            for path in sorted(root.glob("task_*.json")):
                task = self.load(path.stem)
                tasks.append(task)

            return tasks

    # 为尚未认领的任务创建 worktree，并保存绑定。
    def create_worktree(self, name: str, task_id: str) -> str:
        with self._task_write_lock():
            try:
                task = self.load(task_id)
            except (OSError, ValueError) as error:
                return f"无法读取任务 {task_id}：{error}"

            if task.status != "pending" or task.owner is not None:
                return f"任务 {task_id} 必须尚未认领。"

            if task.worktree is not None:
                return f"任务 {task_id} 已绑定 worktree {task.worktree}。"

            for candidate in self.list_tasks():
                if candidate.worktree == name:
                    return f"worktree {name} 已绑定到任务 {candidate.id}。"

            path, error = create_git_worktree(self.workdir, name)
            if path is None:
                return error or "创建 worktree 失败。"

            task.worktree = name
            try:
                self.save(task)
            except (OSError, ValueError) as error:
                return f"worktree 已创建在 {path}，但任务绑定保存失败：{error}"

            return f"已为任务 {task_id} 创建并绑定 worktree：{path}"

    # 确认任务完成且目录已释放，移除 worktree 后清空任务绑定。
    def remove_worktree(self, name: str, *, discard_changes: bool = False) -> str:
        with self._task_write_lock():
            try:
                path = worktree_path(self.workdir, name)
            except ValueError as error:
                return str(error)

            bound_tasks = []
            for task in self.list_tasks():
                if task.worktree != name:
                    continue
                if task.status != "completed":
                    return f"任务 {task.id} 还没完成，暂不能移除 worktree。"
                bound_tasks.append(task)

            if not bound_tasks:
                return f"worktree {name} 没有绑定到任务。"

            # 完成任务后，负责人在本轮结束前还可能继续使用该目录。
            for owner, assignment in self._assignments.items():
                _, cwd = assignment
                if cwd == path:
                    return f"{owner} 的当前回合还在使用这个目录，请等回合结束。"

            ok, output = remove_git_worktree(
                self.workdir, name, discard_changes=discard_changes
            )
            if not ok:
                return output

            for task in bound_tasks:
                task.worktree = None
                try:
                    self.save(task)
                except (OSError, ValueError) as error:
                    return f"目录已移除，但任务 {task.id} 的绑定保存失败：{error}"

            return f"已移除 worktree {name}，并清空任务绑定。Git 分支已保留。"

    # 确定任务的工作目录，并验证任务绑定的 worktree。
    def task_worktree_cwd(self, task: Task) -> tuple[Path | None, str | None]:
        if task.worktree is None:
            return self.workdir.resolve(), None

        return registered_worktree_path(self.workdir, task.worktree)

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
        with self._task_write_lock():
            if not isinstance(add_blocked_by, list):
                raise ValueError("要添加的依赖必须是任务 ID 列表。")

            task = self.load(task_id)
            if task.status != "pending" or task.owner is not None:
                raise ValueError("只有尚未被认领的待开始任务才能修改依赖。")

            # 按第一次出现的顺序保留每个编号，避免重复检查同一条依赖。
            dependencies = []
            seen_ids = set()
            for dependency_id in add_blocked_by:
                if dependency_id in seen_ids:
                    continue
                seen_ids.add(dependency_id)
                dependencies.append(dependency_id)

            for dependency in dependencies:
                if dependency == task_id:
                    raise ValueError("任务不能依赖自己。")

                if not self.exists(dependency):
                    raise ValueError(f"前置任务不存在：{dependency}")

                if dependency in task.blockedBy:
                    continue

                # 如果前置任务已经直接或间接依赖当前任务，双方就会互相等待。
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

    # 查找某个负责人还没完成的任务，找不到就返回 None。
    def owner_in_progress(self, owner: str) -> Task | None:
        with self._lock:
            for task in self.list_tasks():
                if task.owner == owner and task.status == "in_progress":
                    return task
        return None

    # 查找并核对当前分配的工作目录，任务完成后仍可用于收尾。
    def assignment_cwd(self, owner: str) -> tuple[Path | None, str | None]:
        with self._lock:
            assignment = self._assignments.get(owner)
            recorded_cwd = None

            if assignment is None:
                # 进程重启后内存记录会消失，可从任务文件找回仍在执行的任务。
                task = self.owner_in_progress(owner)
                if task is None:
                    return None, None
            else:
                task_id, recorded_cwd = assignment
                task = self.load(task_id)
                if task.owner != owner or task.status not in ("in_progress", "completed"):
                    return None, f"{owner} 的任务分配已失效。"

            cwd, error = self.task_worktree_cwd(task)
            if cwd is None:
                return None, error

            if recorded_cwd is not None and cwd != recorded_cwd:
                return None, f"任务 {task.id} 的工作目录已变更。"

            self._assignments[owner] = (task.id, cwd)
            return cwd, None

    # 读取负责人当前的分配版本和正在执行的任务 ID。
    def current_work_identity(self, owner: str) -> tuple[int, str | None]:
        with self._lock:
            version = self._assignment_versions.get(owner, 0)

            assignment = self._assignments.get(owner)
            if assignment is not None:
                task_id, _ = assignment
                return version, task_id

            task = self.owner_in_progress(owner)
            if task is None:
                return version, None
            return version, task.id

    # 回合结束时，清理已经完成的任务分配记录。
    def release_completed_assignment(self, owner: str) -> bool:
        with self._lock:
            assignment = self._assignments.get(owner)
            if assignment is None:
                return False

            task_id, _ = assignment
            task = self.load(task_id)
            if task.owner != owner or task.status != "completed":
                return False

            self._assignments.pop(owner)
            return True

    # 队友退出时归还未完成的任务，并清理目录记录。
    def release_assignment(self, owner: str) -> bool:
        with self._task_write_lock():
            try:
                task = self.owner_in_progress(owner)
                if task is None:
                    return False

                task.owner = None
                task.status = "pending"
                self.save(task)
                return True
            finally:
                self._assignments.pop(owner, None)

    # 在同一把锁内检查并认领任务，避免多个队友同时领到。
    def claim_task(self, task_id: str, owner: str = "agent") -> str:
        with self._task_write_lock():
            task = self.load(task_id)

            if task.status != "pending":
                return f"任务 {task_id} 当前是 {task.status}，无法认领。"

            if task.owner is not None:
                return f"任务 {task_id} 已由 {task.owner} 认领。"

            current = self.owner_in_progress(owner)
            if current is not None:
                return f"{owner} 需要先完成任务 {current.id}，才能认领新任务。"

            assignment = self._assignments.get(owner)
            if assignment is not None:
                assigned_task_id, _ = assignment
                return f"任务 {assigned_task_id} 的分配仍在使用，请结束当前回合后再认领。"

            dependencies = self.incomplete_dependencies(task)
            if dependencies:
                return f"任务仍被前置任务阻塞：{', '.join(dependencies)}"

            cwd, error = self.task_worktree_cwd(task)
            if cwd is None:
                return f"无法认领任务 {task_id}：{error}"

            task.owner = owner
            task.status = "in_progress"
            self.save(task)
            self._assignments[owner] = (task.id, cwd)
            self._advance_assignment_version(owner)

        print(f"[认领] {task.subject}，负责人：{owner}")
        return f"已认领任务 {task.id}（{task.subject}）。"

    # 完成由当前负责人认领的任务，并报告新解锁的后置任务。
    def complete_task(self, task_id: str, owner: str = "agent") -> str:
        with self._task_write_lock():
            task = self.load(task_id)

            if task.status != "in_progress":
                return f"任务 {task_id} 当前是 {task.status}，无法标记为完成。"

            if task.owner != owner:
                return f"任务 {task_id} 的负责人是 {task.owner}，{owner} 无法完成它。"

            # 先记下已经可以开始的任务，完成当前任务后只报告新解锁的部分。
            ready_before = set()
            for candidate in self.list_tasks():
                if candidate.status != "pending" or not candidate.blockedBy:
                    continue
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

    # 找出尚未认领、且所有前置任务都已完成的任务。
    def scan_unclaimed_tasks(self) -> list[Task]:
        with self._lock:
            ready_tasks = []
            for task in self.list_tasks():
                if task.status != "pending" or task.owner is not None:
                    continue

                if self.incomplete_dependencies(task):
                    continue

                ready_tasks.append(task)

            return ready_tasks

    # 空闲队友用自己的名字认领第一条仍然可用的任务。
    def claim_next_task(self, owner: str) -> Task | None:
        if self.owner_in_progress(owner) is not None:
            return None

        for candidate in self.scan_unclaimed_tasks():
            result = self.claim_task(candidate.id, owner=owner)
            if result.startswith("已认领任务 "):
                return self.load(candidate.id)

        return None
