import os  # 读取 API 密钥，并判断当前操作系统。
from pathlib import Path  # 定位密钥文件，构建工作区内的目录路径。

from anthropic import Anthropic  # 使用兼容 Anthropic 消息协议的客户端请求 DeepSeek。
from anthropic.types import TextBlock  # 用 SDK 的文本块向对话追加输出截断提示。
from dotenv import load_dotenv  # 将项目 .env 中的配置加载到环境变量。

from hooks import trigger_hooks  # 在工具执行前后及对话结束前触发回调。
from subagent import (
    TASK_TOOL,  # 让模型知道如何委派子任务。
    run_subagent,  # 使用独立的对话历史执行子任务。
)
from context_compactor import ContextCompactor  # 控制历史长度，必要时生成摘要。
from background import (
    BackgroundManager,  # 管理后台命令及其结果。
    inject_background_results,  # 把已经结束的后台任务通知加入对话。
    should_run_background,  # 判断模型是否要求在后台运行命令。
)
from tools import (
    SKILL_LOADER,  # 把可用技能的名称和简介加入提示词。
    TASKS,  # 查询主 Agent 的任务目录，释放已完成的任务。
    TEAM_TOOLS,  # 主 Agent 管理队友时可用的工具定义。
    TOOLS,  # 提交给模型的基础工具定义。
    TOOL_HANDLERS,  # 按工具名查找实际执行的函数。
    WORKDIR,  # 存放对话归档、工具输出和团队收件箱的项目根目录。
    run_bash_command,  # 执行后台命令并返回输出和退出码。
)
from memory import (
    build_system,  # 把记忆索引和召回的正文加入系统提示词。
    consolidate_memories,  # 合并重复记忆，整理过期信息。
    extract_memories,  # 从近期对话中提取值得长期保留的信息。
    load_memories,  # 读取与本次问题相关的记忆。
)
from cron_scheduler import (
    CronJob,  # 标注等待模型确认收到的定时任务。
    acknowledge_cron_jobs,  # 确认任务已交给模型并更新调度状态。
)
from message_bus import MessageBus  # 管理主 Agent 和队友各自的收件箱。
from team_runtime import (
    request_teammate_shutdown,  # 向指定队友发出退出请求。
    run_list_teammates,  # 查看队友及其当前状态。
    send_team_message,  # 向团队成员发送普通消息。
    spawn_teammate_thread,  # 在独立线程中启动队友。
    request_teammate_plan,  # 要求队友先提交计划。
    review_teammate_plan,  # 审批队友提交的计划。
)
from mcp_tools import (
    assemble_tool_pool,  # 将已连接服务的工具加入本轮可用工具。
    mcp_clients,  # 查询当前已连接的 MCP 服务。
)

from agent_core import (
    AgentBudget,          # 管理主 Agent 的执行预算。
    BudgetExceeded,       # 捕获执行预算耗尽的异常。
    request_model,        # 向模型发送请求。
    is_context_too_long,  # 判断是否发生上下文超限错误。
    record_response,      # 保存模型回复并提取工具调用块。
    execute_tool_calls,   # 批量执行工具并构建工具结果块。
)

DEFAULT_MAX_TOKENS = 8000  # 每次模型请求默认使用的输出预算。
RETRY_MAX_TOKENS = 16000  # 输出被截断后重试一次时使用的预算。

MODEL = "deepseek-flash"  # 主 Agent、子 Agent、队友、摘要和记忆处理共用的模型。

TRANSCRIPT_DIR = WORKDIR / ".transcripts"  # 存放裁剪或摘要前的对话记录。
TOOL_RESULTS_DIR = WORKDIR / ".task_outputs" / "tool-results"  # 存放被预览替代的工具原文。
MAX_REACTIVE_RETRIES = 1  # 同一次模型请求因输入过长失败时，最多压缩并重试一次。

# 告诉模型应按哪种 Shell 语法生成命令。
if os.name == "nt":
    SHELL = "cmd.exe"
else:
    SHELL = "/bin/sh"

# 让不同轮次共用后台任务记录，后续对话仍可收取先前启动的命令结果。
BACKGROUND = BackgroundManager(run_bash_command)

# Lead 和所有队友共用的收件箱管理对象。
TEAM_BUS = MessageBus(WORKDIR / ".mailboxes")

# 主 Agent 的基础系统提示词。记忆和已连接的 MCP 服务在运行时追加。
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


# 组装主 Agent 的固定工具和处理函数。动态发现的 MCP 工具留到每次请求前再加入。
def _build_agent_tools(client: Anthropic) -> tuple[list[dict], dict]:
    parent_tools = TOOLS + [TASK_TOOL] + TEAM_TOOLS

    # 把主 Agent 收到的子任务交给子 Agent，复用当前客户端和模型。
    def run_task(prompt: str) -> str:
        return run_subagent(prompt, client, MODEL)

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

    # 复制基础工具的处理函数，再登记需要使用当前客户端或团队收件箱的工具。
    parent_handlers = TOOL_HANDLERS.copy()
    parent_handlers["task"] = run_task
    parent_handlers["spawn_teammate"] = run_spawn_teammate
    parent_handlers["list_teammates"] = run_list_teammates
    parent_handlers["send_message"] = run_send_message
    parent_handlers["request_shutdown"] = run_request_shutdown
    parent_handlers["request_plan"] = run_request_plan
    parent_handlers["review_plan"] = run_review_plan

    return parent_tools, parent_handlers


# 执行已通过权限检查的主 Agent 工具，返回本次结果或后台任务的启动通知。
def _execute_agent_tool(block, handlers: dict) -> str:
    handler = handlers.get(block.name)

    try:
        # 只有文件和 Shell 工具需要跟随主 Agent 当前认领的任务目录。
        cwd = None
        if block.name in ("bash", "read_file", "write_file", "edit_file", "glob"):
            cwd, cwd_error = lead_tool_cwd()
            if cwd_error is not None:
                return cwd_error

        # 后台命令立即返回任务编号，后续轮次再收取命令输出。
        if should_run_background(block.name, block.input):
            task_id = BACKGROUND.start(block, cwd=cwd)
            return f"后台任务 {task_id} 已启动，结果会在之后的轮次通知。"

        if handler is None:
            return f"未知工具：{block.name}"

        # 把模型提供的参数字典按参数名传入工具，工作目录由程序额外指定。
        if cwd is not None:
            return handler(**block.input, cwd=cwd)
        return handler(**block.input)
    except Exception as error:
        return f"工具执行失败：{error}"


# 处理一次用户提问或自动事件，反复请求模型、执行工具，并把结果写回同一份历史。
def agent_loop(
    messages: list,
    client: Anthropic,
    active_request: str,
    waiting_for_ack: list[CronJob] | None = None,
) -> None:
    compactor = ContextCompactor(
        client, MODEL, TRANSCRIPT_DIR, TOOL_RESULTS_DIR
    )

    parent_tools, parent_handlers = _build_agent_tools(client)
    # 本次用户提问或自动事件共用一份执行预算。
    budget = AgentBudget()
    rounds_since_todo = 0
    reactive_retries = 0

    # 每次进入主循环时召回一次记忆，同一个问题的后续工具轮次复用这份提示词。
    relevant_memories = load_memories(messages, client, MODEL)
    system_prompt = build_system(SYSTEM, relevant_memories)
    max_tokens = DEFAULT_MAX_TOKENS


    # 请求次数耗尽后直接结束循环，避免继续收取后台通知和压缩上下文。
    while budget.requests < budget.max_requests:
        round_number = budget.requests + 1

        # 判断本轮结束后是否还有足够的请求次数进行重试。
        can_retry = round_number < budget.max_requests

        print(f"----------第{round_number}轮----------")

        # 先加入新通知再压缩。切片赋值保留调用方持有的 messages 列表。
        inject_background_results(messages, BACKGROUND)
        messages[:] = compactor.prepare(messages, active_request)

        try:
            # 上一轮可能刚连接了 MCP 服务，每次请求前重新收集可用工具。
            round_tools, round_handlers = assemble_tool_pool(
                parent_tools, parent_handlers
            )

            round_system = system_prompt
            if mcp_clients:
                round_system += "\n\n已连接的 MCP 服务：" + ", ".join(mcp_clients)

            response = request_model(
                client=client,
                model=MODEL,
                system=round_system,
                messages=messages,
                tools=round_tools,
                max_tokens=max_tokens,
                budget=budget,
            )
            reactive_retries = 0

        # 累计 Token 等执行预算耗尽时，结束本次循环。
        except BudgetExceeded:
            break


        except Exception as error:
            
            # 不同服务的输入超限报错用词不同，只对识别出的错误压缩历史并重试。
            too_long = is_context_too_long(error)

            if too_long and reactive_retries < MAX_REACTIVE_RETRIES:

                # 已经没有下一次请求额度，无需再压缩历史进行重试。
                if not can_retry:
                    break

                print("[输入过长，压缩历史后重试]")
                messages[:] = compactor.reactive_compact(
                    messages, active_request
                )
                reactive_retries += 1
                continue

            TASKS.release_completed_assignment("agent")
            raise

        # 收到首次响应就表示定时任务已送达模型，不必等模型完成所有工具调用。
        if waiting_for_ack:
            try:
                acknowledge_cron_jobs(waiting_for_ack)
            except Exception as error:
                print(f"[定时任务] 确认交付失败：{error}")
            finally:
                waiting_for_ack.clear()

        content_blocks = response.content

        if response.stop_reason == "max_tokens":
            if max_tokens == DEFAULT_MAX_TOKENS and can_retry:
                max_tokens = RETRY_MAX_TOKENS
                print(f"[输出达到上限，使用 {max_tokens} token 重试]")
                continue

            # 增加输出预算后仍被截断，只保留文字，避免执行参数不完整的工具调用。
            content_blocks = []
            for block in response.content:
                if block.type == "text":
                    content_blocks.append(block)

            content_blocks.append(TextBlock(
                type="text",
                text="本轮回复达到输出上限，内容可能不完整。",
            ))

        max_tokens = DEFAULT_MAX_TOKENS
        # 保存处理后的模型回复，并提取本轮工具调用。
        tool_calls = record_response(messages, content_blocks)

        if not tool_calls:
            # Stop 钩子可以追加新要求，此时继续对话，暂不结束本次任务。
            follow_up = trigger_hooks("Stop", messages)

            if follow_up:
                messages.append({"role": "user", "content": follow_up})
                continue

            TASKS.release_completed_assignment("agent")
            stored = extract_memories(messages, client, MODEL)
            if stored > 0:
                consolidate_memories(client, MODEL)
            return

        # 记录本轮是否执行了待办工具，以及是否收到压缩请求。
        used_todo = False
        compact_requested = False

        # 执行主 Agent 的单个工具，处理压缩请求、权限检查和工具钩子。
        def execute_one(block) -> str:
            nonlocal used_todo, compact_requested

            # 压缩需要等本批工具全部执行完毕后再进行。
            if block.name == "compact":
                compact_requested = True
                return "已记录压缩请求，本批工具执行完后压缩历史。"

            # 执行工具前检查权限。
            blocked = trigger_hooks("PreToolUse", block)

            if blocked:
                return str(blocked)

            # 执行工具，并触发执行后的钩子。
            output = _execute_agent_tool(block, round_handlers)
            trigger_hooks("PostToolUse", block, output)

            # 记录本轮是否使用了待办工具。
            if block.name == "todo_write":
                used_todo = True

            return output

        # 批量执行本轮工具，并构建对应的工具结果块。
        results = execute_tool_calls(tool_calls, execute_one)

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

        # 同一轮的工具结果合成一条消息，每个结果用 tool_use_id 对应原始调用。
        messages.append({"role": "user", "content": results})

        if compact_requested:
            messages[:] = compactor.compact_history(messages, active_request)

    # 预算耗尽时，清理已经完成的任务绑定。
    TASKS.release_completed_assignment("agent")

    # 将预算耗尽的提示写入对话历史，交给 main.py 统一打印。
    notice = TextBlock(
        type="text",
        text=f"[主 Agent] 本次执行预算已用完，已请求模型 {budget.requests} 次。已停止本次处理。",
    )

    record_response(messages, [notice])