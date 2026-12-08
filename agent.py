import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from hooks import trigger_hooks

from subagent import TASK_TOOL, run_subagent

from context_compactor import ContextCompactor
from background import BackgroundManager, inject_background_results, should_run_background
from tools import (
    SKILL_LOADER,
    TASKS,
    TEAM_TOOLS,
    TOOLS,
    TOOL_HANDLERS,
    WORKDIR,
    run_bash_command,
)

from memory import build_system, consolidate_memories, extract_memories, load_memories

from cron_scheduler import CronJob, acknowledge_cron_jobs


from message_bus import MessageBus
from team_runtime import (
    request_teammate_shutdown,
    run_list_teammates,
    send_team_message,
    spawn_teammate_thread,
    request_teammate_plan,
    review_teammate_plan,
)


from mcp_tools import assemble_tool_pool, mcp_clients


MODEL = "deepseek-flash"

TRANSCRIPT_DIR = WORKDIR / ".transcripts"
TOOL_RESULTS_DIR = WORKDIR / ".task_outputs" / "tool-results"
MAX_REACTIVE_RETRIES = 1  # 同一次模型请求因输入过长失败时，最多压缩并重试一次。

SHELL = "cmd.exe" if os.name == "nt" else "/bin/sh"

BACKGROUND = BackgroundManager(run_bash_command)

# Lead 和所有队友共用的收件箱管理对象。
TEAM_BUS = MessageBus(WORKDIR / ".mailboxes")

SYSTEM = (
    f"你是一个编程助手，当前工作目录是 {Path.cwd()}。\n"
    f"根据任务选择合适的工具。有对应的文件工具时，优先使用文件工具。使用 {SHELL} 的语法。\n"
    "只有后续操作无需立即等待结果时，才将 bash 的 run_in_background 设为 true。\n"
    "当用户要求在未来的本地时间开始任务，或按固定时间重复执行时，使用 schedule_cron 登记。\n"
    "普通多步骤任务用 todo_write 记录计划和进度。\n"
    "需要记录前置依赖或跨会话保留进度时，用任务工具管理。\n"
    "新建任务计划时，先用 create_task 创建任务，再用返回的真实 ID 调用 update_task 添加依赖。\n"
    "开始执行前用 claim_task 认领，完成后用 complete_task 更新状态。\n"
    "继续已有任务时，先用 list_tasks 查看状态，需要详情时用 get_task。\n"
    "遇到可以独立处理的调研或子任务时，使用 task 委派，并在 prompt 中写清目标。\n"
    "需要队友并行工作时，先向用户说明分工，等用户明确确认后再调用 spawn_teammate。\n"
    "用户确认分工后，先为各项工作创建任务。需要独立工作目录时，"
    "在任务被认领前调用 create_worktree，再把该任务的 task_id 传给 spawn_teammate。\n"
    "启动队友后结束当前回合，等待程序把团队消息送回。协作完成后，用 request_shutdown 让队友退出。\n"
    f"\n\n可用技能：\n{SKILL_LOADER.catalog()}\n\n"
    "如果当前任务适用某个技能，先调用 load_skill 获取完整说明，再按说明执行。"
    "根据工具返回的结果，用中文回答用户。命令执行失败时，说明实际错误。"
)


# 读取项目目录中的 DeepSeek 密钥，创建并返回模型客户端。
def create_client() -> Anthropic:
    load_dotenv(Path(__file__).with_name(".env"))
    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise SystemExit("请在项目目录的 .env 中设置 DEEPSEEK_API_KEY。")

    return Anthropic(
        api_key=api_key,
        base_url="https://api.deepseek.com/anthropic",
    )

# 查询 Lead 这一回合的任务目录，项目根目录沿用工具的默认行为。
def lead_tool_cwd() -> tuple[Path | None, str | None]:
    cwd, error = TASKS.assignment_cwd("agent")
    if cwd == WORKDIR:
        return None, None

    return cwd, error


# 根据对话历史调用模型，并在首次收到回复后确认随请求发送的定时任务。
def agent_loop(
    messages: list,
    client: Anthropic,
    active_request: str,
    waiting_for_ack: list[CronJob] | None = None,
) -> None:
    compactor = ContextCompactor(
        client, MODEL, TRANSCRIPT_DIR, TOOL_RESULTS_DIR
    )

    # 把主 Agent 收到的子任务交给子 Agent，复用当前客户端和模型。
    def run_task(prompt: str) -> str:
        return run_subagent(prompt, client, MODEL)

    parent_tools = TOOLS + [TASK_TOOL] + TEAM_TOOLS

    # 用当前客户端和共享任务表启动一个队友。
    def run_spawn_teammate(
        name: str,
        role: str,
        prompt: str,
        task_id: str | None = None,
        require_plan: bool = False, 
    ) -> str:
        return spawn_teammate_thread(
            name=name,
            role=role,
            prompt=prompt,
            client=client,
            model=MODEL,
            bus=TEAM_BUS,
            tasks=TASKS,
            all_tools=parent_tools,
            all_handlers=TOOL_HANDLERS,
            task_id=task_id,
            require_plan=require_plan,
        )

    # 以 Lead 的身份向队友发送消息。
    def run_send_message(to: str, content: str) -> str:
        return send_team_message(TEAM_BUS, "lead", to, content)

    # 使用 Lead 的团队消息总线，向指定队友发出关机请求。
    def run_request_shutdown(teammate: str) -> str:
        return request_teammate_shutdown(TEAM_BUS, teammate)

    # 通过共享收件箱，要求指定队友提交工作计划。
    def run_request_plan(teammate: str, task: str) -> str:
        return request_teammate_plan(TEAM_BUS, teammate, task)

    # 核对计划所对应的任务分配，并发回 Lead 的审批结果。
    def run_review_plan(
        request_id: str,
        approve: bool,
        feedback: str = "",
    ) -> str:
        return review_teammate_plan(TEAM_BUS, TASKS, request_id, approve, feedback)

    parent_handlers = TOOL_HANDLERS.copy()
    parent_handlers["task"] = run_task
    parent_handlers["spawn_teammate"] = run_spawn_teammate
    parent_handlers["list_teammates"] = run_list_teammates
    parent_handlers["send_message"] = run_send_message
    parent_handlers["request_shutdown"] = run_request_shutdown
    parent_handlers["request_plan"] = run_request_plan
    parent_handlers["review_plan"] = run_review_plan

    round_number = 0
    rounds_since_todo = 0
    reactive_retries = 0

    relevant_memories = load_memories(messages, client, MODEL)
    system_prompt = build_system(SYSTEM, relevant_memories)

    while True:

        round_number +=1
        print(f"----------第{round_number}轮----------")
        messages[:] = compactor.prepare(messages, active_request)
        inject_background_results(messages, BACKGROUND)
        try:
            round_tools, round_handlers = assemble_tool_pool(
                parent_tools, parent_handlers
            )

            round_system = system_prompt
            if mcp_clients:
                round_system += "\n\n已连接的 MCP 服务：" + ", ".join(mcp_clients)

            response = client.messages.create(
                model=MODEL,
                system=round_system,
                messages=messages,
                tools=round_tools,
                max_tokens=8000,
            )
            reactive_retries = 0

        except Exception as error:
            error_text = str(error).lower()
            too_long = (
                "prompt_too_long" in error_text
                or "prompt is too long" in error_text
                or "too many tokens" in error_text
            )

            if too_long and reactive_retries < MAX_REACTIVE_RETRIES:
                print("[输入过长，压缩历史后重试]")
                messages[:] = compactor.reactive_compact(
                    messages, active_request
                )
                reactive_retries += 1
                continue

            TASKS.release_completed_assignment("agent")
            raise
        messages.append({"role": "assistant", "content": response.content})

        if waiting_for_ack:
            try:
                acknowledge_cron_jobs(waiting_for_ack)
            except Exception as error:
                print(f"[定时任务] 确认交付失败：{error}")
            finally:
                waiting_for_ack.clear()

        tool_calls = []

        for block in response.content:
            if block.type == "tool_use":
                tool_calls.append(block)    

        if not tool_calls:
            follow_up = trigger_hooks("Stop", messages)

            if follow_up:
                messages.append({"role": "user", "content": follow_up})
                continue
            TASKS.release_completed_assignment("agent")
            stored = extract_memories(messages, client, MODEL)
            if stored > 0:
                consolidate_memories(client, MODEL)
            return

        results = []
        used_todo = False
        compact_requested = False

        for block in tool_calls:

            if block.name == "compact":
                compact_requested = True
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": "已记录压缩请求，本批工具执行完后压缩历史。",
                })
                continue

            blocked = trigger_hooks("PreToolUse", block)

            if blocked:
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(blocked),
                })
                continue

            handler = round_handlers.get(block.name)

            try:
                cwd = None
                cwd_error = None
                if block.name in ("bash", "read_file", "write_file", "edit_file", "glob"):
                    cwd, cwd_error = lead_tool_cwd()

                if cwd_error is not None:
                    output = cwd_error
                elif should_run_background(block.name, block.input):
                    task_id = BACKGROUND.start(block, cwd=cwd)
                    output = f"后台任务 {task_id} 已启动，结果会在之后的轮次通知。"
                elif handler is None:
                    output = f"未知工具：{block.name}"
                elif cwd is not None:
                    output = handler(**block.input, cwd=cwd)
                else:
                    output = handler(**block.input)
            except Exception as error:
                output = f"工具执行失败：{error}"

            trigger_hooks("PostToolUse", block, output)
            
            if block.name == "todo_write":
                used_todo = True

            results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": output,
            })
        if used_todo:
            rounds_since_todo = 0
        else:
            rounds_since_todo += 1

        if rounds_since_todo >= 3:
            results.append({
                "type": "text",
                "text": "<reminder>请检查当前任务的进度，并用当前采用的待办或任务工具更新状态。</reminder>",
            })
            rounds_since_todo = 0

        messages.append({"role": "user", "content": results})

        if compact_requested:
            messages[:] = compactor.compact_history(messages, active_request)
