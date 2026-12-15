import re  # 用正则表达式检查 worktree 名称的格式。
from pathlib import Path  # 拼接目录路径，并检查路径实际指向哪里。
import subprocess  # 启动 Git 子进程，并读取它的输出和退出码。


# 名称允许 1 到 64 个字符，必须以字母或数字开头。
VALID_WORKTREE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


# 检查 worktree 名称，合法时返回 None。
def validate_worktree_name(name: str) -> str | None:
    if not isinstance(name, str) or not VALID_WORKTREE_NAME.fullmatch(name):
        return "名称须以字母或数字开头，只能包含字母、数字、点、下划线和短横线。"

    if ".." in name:
        return "名称不能包含连续两个点。"

    return None


# 根据名称找到 worktree 路径，并确认它位于项目的 .worktrees 目录下。
def worktree_path(workdir: Path, name: str) -> Path:
    error = validate_worktree_name(name)
    if error is not None:
        raise ValueError(error)

    workspace = workdir.resolve()
    root = (workspace / ".worktrees").resolve()
    path = (root / name).resolve()

    if not root.is_relative_to(workspace):
        raise ValueError(".worktrees 目录指向了项目外。")

    if path == root or not path.is_relative_to(root):
        raise ValueError(f"worktree 路径超出了 .worktrees 目录：{name}")

    return path


# 在项目目录执行一条 Git 命令，返回是否成功和输出内容。
def run_git(workdir: Path, args: list[str]) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=workdir,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return False, str(error)

    if result.returncode == 0:
        return True, result.stdout

    output = result.stderr or result.stdout
    error_message = output.strip()
    if not error_message:
        error_message = f"Git 退出码：{result.returncode}"
    return False, error_message


# 读取 Git 已登记的 worktree，按目录保存每条记录。
def registered_worktrees(
    workdir: Path,
) -> tuple[dict[Path, dict[str, str]], str | None]:
    ok, output = run_git(workdir, ["worktree", "list", "--porcelain", "-z"])
    if not ok:
        return {}, output

    entries: dict[Path, dict[str, str]] = {}
    current: dict[str, str] = {}

    # Git 的 -z 输出用空字符分隔字段，遇到空字段表示这一条目录记录结束。
    for item in output.split("\0"):
        if not item:
            raw_path = current.get("worktree")
            if raw_path:
                entries[Path(raw_path).resolve()] = current
            current = {}
            continue

        # 只按第一个空格拆分，避免把带空格的路径拆成几段。
        key, _, value = item.partition(" ")
        current[key] = value

    return entries, None


# 根据 worktree 名称生成对应的 Git 分支名。
def worktree_branch(name: str) -> str:
    return f"wt/{name}"


# 确认 worktree 已在 Git 登记、目录存在，并且签出了预期分支。
def registered_worktree_path(
    workdir: Path,
    name: str,
) -> tuple[Path | None, str | None]:
    try:
        path = worktree_path(workdir, name)
    except ValueError as error:
        return None, str(error)

    entries, error = registered_worktrees(workdir)
    if error is not None:
        return None, error

    if path not in entries:
        return None, f"Git 没有登记这个 worktree：{name}"

    if not path.is_dir():
        return None, f"找不到 worktree 目录：{path}"

    expected_branch = f"refs/heads/{worktree_branch(name)}"
    if entries[path].get("branch") != expected_branch:
        return None, f"worktree {name} 必须使用分支 {worktree_branch(name)}。"

    return path, None


# 从当前提交创建独立的 Git 工作目录和分支。
def create_git_worktree(
    workdir: Path,
    name: str,
) -> tuple[Path | None, str | None]:
    try:
        path = worktree_path(workdir, name)
    except ValueError as error:
        return None, str(error)

    branch = worktree_branch(name)

    ok, output = run_git(workdir, ["rev-parse", "--show-toplevel"])
    if not ok or Path(output.strip()).resolve() != workdir.resolve():
        return None, "请从 Git 仓库的根目录创建 worktree。"

    if path.exists():
        return None, f"目标目录已经存在：{path}"

    entries, error = registered_worktrees(workdir)
    if error is not None:
        return None, error
    if path in entries:
        return None, f"Git 已经登记了这个目录：{path}"

    ok, output = run_git(workdir, ["check-ref-format", "--branch", branch])
    if not ok:
        return None, f"分支名无效：{output}"

    branch_exists, _ = run_git(
        workdir, ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"]
    )
    if branch_exists:
        return None, f"分支已经存在：{branch}"

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        return None, str(error)

    ok, output = run_git(
        workdir, ["worktree", "add", "-b", branch, str(path), "HEAD"]
    )
    if not ok:
        return None, f"创建 worktree 失败，请检查目录 {path} 和分支 {branch}。Git 输出：{output}"

    return path, None


# 验证并移除 Git worktree 的工作目录，保留对应分支。
def remove_git_worktree(
    workdir: Path,
    name: str,
    *,
    discard_changes: bool = False,
) -> tuple[bool, str]:
    path, error = registered_worktree_path(workdir, name)
    if path is None:
        return False, error or f"找不到 worktree {name}。"

    # 目录中可能还留有被 Git 忽略的文件，移除前也要检查这些文件。
    ok, status = run_git(path, ["status", "--porcelain", "--ignored"])
    if not ok:
        return False, f"无法检查 worktree 的文件状态：{status}"

    if status.strip() and not discard_changes:
        return False, f"worktree {name} 还有未提交或额外文件，请先处理。"

    args = ["worktree", "remove"]
    if discard_changes:
        args.append("--force")
    args.append(str(path))

    return run_git(workdir, args)
