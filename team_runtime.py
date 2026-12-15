import threading  # 创建队友线程并检查它是否还在运行。
from pathlib import Path  # 标注队友执行命令和读写文件的目录。

from anthropic import Anthropic  # 标注队友共用的模型客户端。

from task_store import TaskStore  # 认领和完成任务，查询队友当前的工作目录。
from hooks import execute_tool  # 检查权限并执行一次工具调用。
from tools import (
    run_bash_command,  # 在队友线程中同步执行命令。
    run_edit,  # 在指定文件中替换一段文字。
    run_glob,  # 按通配符查找路径。
    run_read,  # 读取任务目录内的文件。
    run_write,  # 创建或覆盖任务目录内的文件。
    SUBMIT_PLAN_TOOL,  # 告诉队友如何向主 Agent 提交计划。
)
from message_bus import (
    MessageBus,  # 收发主 Agent 和各队友之间的消息。
    is_valid_agent_name,  # 确认队友名称可以用作收件箱文件名。
)
from team_protocol import (
    ProtocolState,  # 描述一条退出请求或计划审批请求。
    new_request_id,  # 为新请求生成尚未使用的编号。
    pending_requests,  # 按编号查询请求的发起人、接收人和处理状态。
    team_lock,  # 保护多个线程共享的队友和请求记录。
)

from agent_core import (
    AgentBudget,         # 管理当前队友的请求次数和 Token 消耗。
    request_model,       # 向模型发送请求。
    record_response,     # 保存模型回复并提取工具调用块。
    execute_tool_calls,  # 批量执行工具并构建工具结果块。
    extract_text,        # 提取模型回复中的文本内容。
)

# 空闲队友每次等待来信的秒数，超时后再去检查任务板。
IDLE_SCAN_INTERVAL = 2.0

# 这两个名字留给 Lead 的收件箱和主 Agent 的任务身份。
RESERVED_TEAMMATE_NAMES = {"lead", "agent"}

# 按队友名字记录已经启动的线程，用于检查同名队友是否还在运行。
teammate_threads: dict[str, threading.Thread] = {}

# 按队友名记录是否需要提交计划、是否仍在等待审批或已有审批结果。没有记录时无需审批。
plan_gates: dict[str, str] = {}

# 按队友名查找本次计划的请求编号，收到回信时据此排除已过期的审批。
plan_request_ids: dict[str, str] = {}

# 按队友名记录线程状态，只存在内存中。
teammate_states: dict[str, str] = {}


# 把普通消息发给 Lead 或仍在线的队友。
def send_team_message(
    bus: MessageBus,
    sender: str,
    to: str,
    content: str,
) -> str:
    with team_lock:
        if to != "lead":
            thread = teammate_threads.get(to)
            if thread is None or not thread.is_alive():
                return f"队友 {to} 不在线，消息未发送。"

        bus.send(sender, to, content)

    return f"已向 {to} 发送消息。"


# 每名队友有自己的对话历史和执行线程，与其他成员共用任务板和消息系统。
class TeammateRuntime:
    # 保存队友的身份和协作对象，建立它自己的对话历史。
    def __init__(
        self,
        name: str,
        role: str,
        prompt: str,
        client: Anthropic,
        model: str,
        bus: MessageBus,
        tasks: TaskStore,
        task_id: str | None = None,
    ) -> None:
        self.name = name
        self.client = client
        self.model = model
        self.bus = bus
        self.tasks = tasks
        
        # 每名队友拥有独立的执行预算。
        self.budget = AgentBudget()

        self.system = (
            f"你是团队成员 {name}，角色是{role}。"
            "完成分配给你的任务后，调用 complete_task，再简要汇报结果。"
            "如果第一条消息里有「已分配任务」，可以直接开始。"
            "团队协调者的名字是 lead。"
        )

        first_message = prompt
        if task_id is not None:
            task = self.tasks.load(task_id)
            first_message += (
                f"\n\n[已分配任务 {task.id}] {task.subject}\n"
                f"{task.description}"
            )

        self.messages = [{"role": "user", "content": first_message}]

    # 成功认领新任务后，重置执行预算，并清除上一项任务的计划记录。
    def reset_for_new_assignment(self) -> None:
        self.budget = AgentBudget()

        with team_lock:
            gate = plan_gates.get(self.name, "not_required")

            if gate != "not_required":
                plan_gates[self.name] = "required"

            plan_request_ids.pop(self.name, None)

    # 用当前队友的名字认领任务，成功后重置旧计划。
    def claim(self, task_id: str) -> str:
        result = self.tasks.claim_task(task_id, owner=self.name)
        if result.startswith("已认领任务 "):
            self.reset_for_new_assignment()

        return result

    # 检查计划审批状态，通过后把任务标记为完成。
    def complete(self, task_id: str) -> str:
        with team_lock:
            gate = plan_gates.get(self.name, "not_required")
            if gate in ("required", "pending", "rejected"):
                return f"计划状态为 {gate}。Lead 批准计划后才能标记任务完成。"

            return self.tasks.complete_task(task_id, owner=self.name)

    # 以当前队友的身份发送消息。
    def send_message(self, to: str, content: str) -> str:
        return send_team_message(self.bus, self.name, to, content)

    # 登记队友提交的计划，并发给 Lead 审批。
    def submit_plan(self, plan: str) -> str:
        work_version, task_id = self.tasks.current_work_identity(self.name)

        with team_lock:
            if plan_gates.get(self.name) == "pending":
                return "已有一份计划正在等待审批。"

            request_id = new_request_id()
            pending_requests[request_id] = ProtocolState(
                request_id=request_id,
                type="plan_approval",
                sender=self.name,
                target="lead",
                status="pending",
                payload=plan,
                work_version=work_version,
                task_id=task_id,
            )

            try:
                self.bus.send(
                    self.name,
                    "lead",
                    plan,
                    msg_type="plan_approval_request",
                    metadata={"request_id": request_id},
                )
            except Exception:
                pending_requests.pop(request_id)
                raise

            plan_gates[self.name] = "pending"
            plan_request_ids[self.name] = request_id

        return f"计划已提交，请等待 Lead 审批。请求编号：{request_id}"

    # 核对关机请求，确认有效后向 Lead 发送回复。
    def handle_shutdown_request(self, message: dict) -> bool:
        request_id = message.get("metadata", {}).get("request_id")
        if not isinstance(request_id, str):
            return False

        with team_lock:
            state = pending_requests.get(request_id)
            if state is None:
                return False

            if (
                message.get("from") != "lead"
                or message.get("to") != self.name
                or state.type != "shutdown"
                or state.sender != "lead"
                or state.target != self.name
                or state.status != "pending"
            ):
                return False

            self.bus.send(
                self.name,
                "lead",
                "已收到关机请求，即将退出。",
                msg_type="shutdown_response",
                metadata={"request_id": request_id, "approve": True},
            )

            teammate_states[self.name] = "stopping"

        return True

    # 核对 Lead 的审批回信，更新队友的计划状态并返回通知。
    def apply_plan_response(self, message: dict) -> str | None:
        metadata = message.get("metadata", {})
        request_id = metadata.get("request_id")
        approve = metadata.get("approve")
        if not isinstance(request_id, str) or not isinstance(approve, bool):
            return None

        if message.get("from") != "lead" or message.get("to") != self.name:
            return None

        if approve:
            status = "approved"
        else:
            status = "rejected"

        with team_lock:
            if plan_request_ids.get(self.name) != request_id:
                return None
            if plan_gates.get(self.name) != "pending":
                return None

            state = pending_requests.get(request_id)
            if (
                state is None
                or state.type != "plan_approval"
                or state.sender != self.name
                or state.target != "lead"
                or state.status != status
            ):
                return None

            # 同一队友可能已换了任务，旧计划的回复不能授权新的任务。
            work_version, task_id = self.tasks.current_work_identity(self.name)
            if state.work_version != work_version or state.task_id != task_id:
                return None

            plan_gates[self.name] = status
            plan_request_ids.pop(self.name)

        return f"[计划审批 {status}] {message['content']}"

    # 处理队友的收件箱，收到有效的关机请求时返回 True。
    def handle_inbox(self, inbox: list[dict]) -> bool:
        work_messages = []

        for message in inbox:
            message_type = message.get("type", "message")

            if message_type == "shutdown_request":
                if self.handle_shutdown_request(message):
                    return True
                continue

            if message_type == "plan_request":
                content = message["content"]
                work_messages.append(f"[Lead 要求先提交计划] {content}")
                continue

            if message_type == "plan_approval_response":
                notice = self.apply_plan_response(message)
                if notice is not None:
                    work_messages.append(notice)
                continue

            if message_type != "message":
                continue

            sender = message["from"]
            content = message["content"]
            work_messages.append(f"[来自 {sender} 的消息] {content}")

        if work_messages:
            self.messages.append({
                "role": "user",
                "content": "\n".join(work_messages),
            })

        return False

    # 等待消息或任务，有工作时返回 True，确认关机时返回 False。
    def wait_for_work(self) -> bool:
        while True:
            inbox = self.bus.wait_for_messages(
                self.name,
                timeout=IDLE_SCAN_INTERVAL,
            )

            if inbox:
                previous_count = len(self.messages)
                if self.handle_inbox(inbox):
                    return False
                if len(self.messages) > previous_count:
                    return True
                continue

            with team_lock:
                waiting_for_plan = plan_gates.get(self.name) == "pending"

            # 等待审批时只处理来信，不自动领取下一项任务。
            if waiting_for_plan:
                continue

            task = self.tasks.owner_in_progress(self.name)
            action = "继续任务"

            if task is None:
                task = self.tasks.claim_next_task(self.name)
                if task is not None:
                    self.reset_for_new_assignment()
                action = "自动认领任务"

            if task is None:
                continue

            self.messages.append({
                "role": "user",
                "content": f"[{action} {task.id}] {task.subject}\n{task.description}",
            })
            return True

    # 先按计划状态限制写文件和执行命令，再交给通用工具执行器检查权限。
    def run_tool(self, block, handlers: dict) -> str:
        if block.name in ("bash", "write_file", "edit_file"):
            with team_lock:
                gate = plan_gates.get(self.name, "not_required")

            if gate not in ("not_required", "approved"):
                return f"计划状态为 {gate}。Lead 批准计划后才能执行 {block.name}。"

        return execute_tool(block, handlers)

    # 执行一轮队友的模型请求、工具调用或结果汇报。
    def work(self, tools: list[dict], handlers: dict) -> str:
        # 读取自己的收件箱，处理新指令、计划审批和关机请求。
        inbox = self.bus.read_inbox(self.name)

        if self.handle_inbox(inbox):
            return "stop"

        # 将当前队友标记为工作状态。
        with team_lock:
            teammate_states[self.name] = "working"

        # 请求模型，失败时向主 Agent 汇报错误。
        try:
            response = request_model(
                client=self.client,
                model=self.model,
                system=self.system,
                messages=self.messages,
                tools=tools,
                max_tokens=8000,
                budget=self.budget,
            )
        except Exception as error:
            self.bus.send(self.name, "lead", str(error), msg_type="error")
            return "stop"

        # 保存模型回复，并提取本轮的工具调用。
        tool_calls = record_response(self.messages, response.content)

        if tool_calls:
            # 给当前队友的单次工具调用补上它自己的工具函数表。
            def execute_one(block) -> str:
                return self.run_tool(block, handlers)

            # 执行全部工具，将结果加入当前队友的上下文。
            results = execute_tool_calls(tool_calls, execute_one)
            self.messages.append({"role": "user", "content": results})

            return "continue"

        # 模型没有请求工具，准备结束本轮工作。
        with team_lock:
            # 如果任务已经完成，释放任务分配并清除对应的计划记录。
            if self.tasks.release_completed_assignment(self.name):
                self.budget = AgentBudget()
                plan_gates.pop(self.name, None)
                plan_request_ids.pop(self.name, None)

            teammate_states[self.name] = "idle"
            waiting_for_plan = plan_gates.get(self.name) == "pending"

        # 如果正在等待计划审批，暂时不汇报工作结论。
        if waiting_for_plan:
            return "idle"

        # 提取模型的最终回答，发送给主 Agent。
        summary = extract_text(response.content).strip()

        if summary:
            self.bus.send(self.name, "lead", summary, msg_type="result")

        # 告知主 Agent 当前队友已经空闲。
        self.bus.send(
            self.name, "lead", "等待下一项任务。", msg_type="idle_notification"
        )

        return "idle"

    # 从现有工具表中挑出队友能用的工具，并绑定对应的处理函数。
    def build_tools(
        self,
        all_tools: list[dict],
        all_handlers: dict,
    ) -> tuple[list[dict], dict]:
        handlers = {
            "list_tasks": all_handlers["list_tasks"],
            "claim_task": self.claim,
            "complete_task": self.complete,
            "bash": self.bash,
            "read_file": self.read,
            "write_file": self.write,
            "edit_file": self.edit,
            "glob": self.glob,
            "send_message": self.send_message,
            "submit_plan": self.submit_plan,
        }

        tools = []
        for tool in all_tools:
            if tool["name"] in handlers:
                tools.append(tool)
        tools.append(SUBMIT_PLAN_TOOL)

        return tools, handlers

    # 运行队友循环，退出时释放未完成的任务并移除线程登记。
    def run(self, all_tools: list[dict], all_handlers: dict) -> None:
        try:
            tools, handlers = self.build_tools(all_tools, all_handlers)
            state = "continue"

            # continue 直接进入下一轮，idle 等待消息或任务，stop 退出线程。
            while state != "stop":
                if state == "idle" and not self.wait_for_work():
                    break

                state = self.work(tools, handlers)

        except Exception as error:
            self.bus.send(self.name, "lead", str(error), msg_type="error")
        finally:
            try:
                self.tasks.release_assignment(self.name)
            except Exception as error:
                self.bus.send(
                    self.name,
                    "lead",
                    f"释放任务失败：{error}",
                    msg_type="error",
                )
            finally:
                with team_lock:
                    registered = teammate_threads.get(self.name)
                    if registered is threading.current_thread():
                        teammate_threads.pop(self.name)
                        teammate_states.pop(self.name, None)
                        plan_gates.pop(self.name, None)
                        plan_request_ids.pop(self.name, None)

    # 查找队友当前使用的任务目录，尚未认领时返回提示。
    def current_cwd(self) -> tuple[Path | None, str | None]:
        cwd, error = self.tasks.assignment_cwd(self.name)
        if cwd is None and error is None:
            return None, "请先认领任务，再使用文件或 Shell 工具。"

        return cwd, error

    # 在当前任务目录同步执行 Shell 命令。
    def bash(self, command: str, run_in_background: bool = False) -> str:
        if run_in_background:
            return "队友在自己的线程里同步执行 Shell。请将 run_in_background 设为 false。"

        cwd, error = self.current_cwd()
        if error is not None:
            return error

        output, _ = run_bash_command(command, cwd=cwd)
        return output

    # 从当前任务目录读取文件。
    def read(self, path: str, limit: int | None = None) -> str:
        cwd, error = self.current_cwd()
        if error:
            return error
        return run_read(path, limit=limit, cwd=cwd)

    # 从当前任务目录解析路径并写入文件。
    def write(self, path: str, content: str) -> str:
        cwd, error = self.current_cwd()
        if error:
            return error
        return run_write(path, content, cwd=cwd)

    # 从当前任务目录解析路径并编辑文件。
    def edit(self, path: str, old_text: str, new_text: str) -> str:
        cwd, error = self.current_cwd()
        if error:
            return error
        return run_edit(path, old_text, new_text, cwd=cwd)

    # 从当前任务目录开始查找路径。
    def glob(self, pattern: str) -> str:
        cwd, error = self.current_cwd()
        if error:
            return error
        return run_glob(pattern, cwd=cwd)


# 检查队友名称，按需分配首项任务，然后启动队友线程。
def spawn_teammate_thread(
    name: str,
    role: str,
    prompt: str,
    *,
    client: Anthropic,
    model: str,
    bus: MessageBus,
    tasks: TaskStore,
    all_tools: list[dict],
    all_handlers: dict,
    task_id: str | None = None,
    require_plan: bool = False,
) -> str:
    if not is_valid_agent_name(name):
        return f"队友名称不合法：{name}"

    if name.casefold() in RESERVED_TEAMMATE_NAMES:
        return f"名称 {name} 已保留，请给队友换一个名字。"

    with team_lock:
        for existing_name, existing_thread in teammate_threads.items():
            if existing_name.casefold() == name.casefold() and existing_thread.is_alive():
                return f"队友 {existing_name} 已在运行。"

        # 先认领再启动线程，避免队友启动时首项任务已被其他队友取走。
        if task_id is not None:
            result = tasks.claim_task(task_id, owner=name)
            if not result.startswith("已认领任务 "):
                return f"无法启动队友 {name}：{result}"

        try:
            if require_plan:
                plan_gates[name] = "required"
                prompt += (
                    "\n\n请先调用 submit_plan 提交工作计划，"
                    "等 Lead 批准后再修改文件或执行 Shell 命令。"
                )

            runtime = TeammateRuntime(
                name=name,
                role=role,
                prompt=prompt,
                client=client,
                model=model,
                bus=bus,
                tasks=tasks,
                task_id=task_id,
            )
            thread = threading.Thread(
                target=runtime.run,
                args=(all_tools, all_handlers),
                name=f"teammate-{name}",
                daemon=True,
            )
            thread.start()
        except Exception:
            plan_gates.pop(name, None)
            if task_id is not None:
                tasks.release_assignment(name)
            raise

        teammate_threads[name] = thread

    if task_id is not None:
        return f"队友 {name} 已启动，首项任务是 {task_id}。"

    return f"队友 {name} 已启动。"


# 列出在线队友及其当前工作状态。
def run_list_teammates() -> str:
    labels = {
        "working": "工作中",
        "idle": "空闲",
        "waiting_approval": "等待审批",
        "stopping": "正在退出",
    }

    lines = []
    with team_lock:
        for name, thread in sorted(teammate_threads.items()):
            if not thread.is_alive():
                continue

            state = teammate_states.get(name, "working")
            if state == "idle" and plan_gates.get(name) == "pending":
                state = "waiting_approval"

            lines.append(f"{name}：{labels[state]}")

    if not lines:
        return "当前没有在线队友。"

    return "在线队友：\n" + "\n".join(lines)


# 登记一条关机请求，并发送到指定在线队友的收件箱。
def request_teammate_shutdown(bus: MessageBus, teammate: str) -> str:
    with team_lock:
        thread = teammate_threads.get(teammate)
        if thread is None or not thread.is_alive():
            return f"队友 {teammate} 不在线。"

        request_id = new_request_id()
        pending_requests[request_id] = ProtocolState(
            request_id=request_id,
            type="shutdown",
            sender="lead",
            target=teammate,
            status="pending",
            payload="",
        )

        try:
            bus.send(
                "lead",
                teammate,
                "请完成当前步骤，然后退出队友循环。",
                msg_type="shutdown_request",
                metadata={"request_id": request_id},
            )
        except Exception:
            pending_requests.pop(request_id)
            raise

    return f"已向 {teammate} 发出关机请求，编号为 {request_id}。"


# 要求在线队友先提交一份工作计划。
def request_teammate_plan(bus: MessageBus, teammate: str, task: str) -> str:
    with team_lock:
        thread = teammate_threads.get(teammate)
        if thread is None or not thread.is_alive():
            return f"队友 {teammate} 不在线。"

        bus.send("lead", teammate, task, msg_type="plan_request")
        plan_gates[teammate] = "required"

    return f"已要求 {teammate} 提交工作计划。"


# 核对计划是否属于队友当前的任务分配，并发送审批结果。
def review_teammate_plan(
    bus: MessageBus,
    tasks: TaskStore,
    request_id: str,
    approve: bool,
    feedback: str = "",
) -> str:
    with team_lock:
        state = pending_requests.get(request_id)
        if state is None or state.type != "plan_approval":
            return f"找不到计划请求 {request_id}。"

        if state.status != "pending":
            return f"计划 {request_id} 当前状态为 {state.status}，无法再次审批。"

        teammate = state.sender
        if (
            plan_request_ids.get(teammate) != request_id
            or plan_gates.get(teammate) != "pending"
        ):
            return f"计划 {request_id} 已不在当前审批流程中。"

        work_version, task_id = tasks.current_work_identity(teammate)
        if state.work_version != work_version or state.task_id != task_id:
            return f"计划 {request_id} 对应的任务分配已经变更。"

        if approve:
            decision = "approved"
            default_feedback = "计划已批准。"
        else:
            decision = "rejected"
            default_feedback = "请修改计划后重新提交。"

        if not feedback:
            feedback = default_feedback

        bus.send(
            "lead",
            teammate,
            feedback,
            msg_type="plan_approval_response",
            metadata={"request_id": request_id, "approve": approve},
        )
        # 回信写入队友收件箱后才更新请求表，队友读到回信时再更新自己的审批状态。
        state.status = decision

    return f"计划 {request_id} 的审批结果已发给 {teammate}。"
