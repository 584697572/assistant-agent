from anthropic import Anthropic  # 标注队友使用的模型客户端。

from task_store import TaskStore

from hooks import execute_tool

from pathlib import Path  # 标注队友使用的工作目录路径。

from tools import run_bash_command, run_edit, run_glob, run_read, run_write,SUBMIT_PLAN_TOOL

import threading  # 创建队友线程，并检查线程是否还在运行。

from message_bus import MessageBus, is_valid_agent_name
from team_protocol import ProtocolState, new_request_id, pending_requests, team_lock


# 空闲队友等收件箱的时长，超时后去检查任务表。
IDLE_SCAN_INTERVAL = 2.0

# 这两个名字留给 Lead 的收件箱和主 Agent 的任务身份。
RESERVED_TEAMMATE_NAMES = {"lead", "agent"}

# 按队友名字记录已经启动的线程，用于检查同名队友是否还在运行。
teammate_threads: dict[str, threading.Thread] = {}

# 按队友名字记录它当前的计划审批状态。
plan_gates: dict[str, str] = {}

# 按队友名字记录当前正在审批的计划请求编号。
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


    # 认领新任务后清掉旧计划编号，保留提交计划的要求。
    def reset_plan_for_new_assignment(self) -> None:
        with team_lock:
            gate = plan_gates.get(self.name, "not_required")
            if gate != "not_required":
                plan_gates[self.name] = "required"

            plan_request_ids.pop(self.name, None)

    # 用当前队友的名字认领任务，成功后重置旧计划。
    def claim(self, task_id: str) -> str:
        result = self.tasks.claim_task(task_id, owner=self.name)
        if result.startswith("已认领任务 "):
            self.reset_plan_for_new_assignment()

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

        status = "approved" if approve else "rejected"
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

            if waiting_for_plan:
                continue

            task = self.tasks.owner_in_progress(self.name)
            action = "继续任务"

            if task is None:
                task = self.tasks.claim_next_task(self.name)
                if task is not None:
                    self.reset_plan_for_new_assignment()
                action = "自动认领任务"

            if task is None:
                continue

            self.messages.append({
                "role": "user",
                "content": f"[{action} {task.id}] {task.subject}\n{task.description}",
            })
            return True

    # 检查计划审批状态，通过后走原有的工具执行流程。
    def run_tool(self, block, handlers: dict) -> str:
        if block.name in ("bash", "write_file", "edit_file"):
            with team_lock:
                gate = plan_gates.get(self.name, "not_required")

            if gate not in ("not_required", "approved"):
                return f"计划状态为 {gate}。Lead 批准计划后才能执行 {block.name}。"

        return execute_tool(block, handlers)

    # 执行一轮队友的模型调用、工具处理或结果汇报。
    def work(self, tools: list[dict], handlers: dict) -> str:
        inbox = self.bus.read_inbox(self.name)
        if self.handle_inbox(inbox):
            return "stop"

        with team_lock:
            teammate_states[self.name] = "working"

        try:
            response = self.client.messages.create(
                model=self.model,
                system=self.system,
                messages=self.messages,
                tools=tools,
                max_tokens=8000,
            )
        except Exception as error:
            self.bus.send(self.name, "lead", str(error), msg_type="error")
            return "stop"

        self.messages.append({"role": "assistant", "content": response.content})

        results = []
        text_parts = []

        for block in response.content:
            if block.type == "tool_use":
                output = self.run_tool(block, handlers)
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": output,
                })
            elif block.type == "text":
                text_parts.append(block.text)

        if results:
            self.messages.append({"role": "user", "content": results})
            return "continue"

        with team_lock:
            if self.tasks.release_completed_assignment(self.name):
                plan_gates.pop(self.name, None)
                plan_request_ids.pop(self.name, None)

            teammate_states[self.name] = "idle"
            waiting_for_plan = plan_gates.get(self.name) == "pending"

        if waiting_for_plan:
            return "idle" 

        summary = "\n".join(text_parts).strip()
        if summary:
            self.bus.send(self.name, "lead", summary, msg_type="result")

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
        return error or run_read(path, limit=limit, cwd=cwd)

    # 从当前任务目录解析路径并写入文件。
    def write(self, path: str, content: str) -> str:
        cwd, error = self.current_cwd()
        return error or run_write(path, content, cwd=cwd)

    # 从当前任务目录解析路径并编辑文件。
    def edit(self, path: str, old_text: str, new_text: str) -> str:
        cwd, error = self.current_cwd()
        return error or run_edit(path, old_text, new_text, cwd=cwd)

    # 从当前任务目录开始查找路径。
    def glob(self, pattern: str) -> str:
        cwd, error = self.current_cwd()
        return error or run_glob(pattern, cwd=cwd)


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

        if not feedback:
            feedback = "计划已批准。" if approve else "请修改计划后重新提交。"

        bus.send(
            "lead",
            teammate,
            feedback,
            msg_type="plan_approval_response",
            metadata={"request_id": request_id, "approve": approve},
        )
        state.status = "approved" if approve else "rejected"

    return f"计划 {request_id} 的审批结果已发给 {teammate}。"