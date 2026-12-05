import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from hooks import trigger_hooks

from subagent import TASK_TOOL, run_subagent

from context_compactor import ContextCompactor
from background import BackgroundManager, inject_background_results, should_run_background
from tools import SKILL_LOADER, TOOLS, TOOL_HANDLERS, WORKDIR, run_bash_command

from memory import build_system, consolidate_memories, extract_memories, load_memories

from cron_scheduler import CronJob, acknowledge_cron_jobs


MODEL = "deepseek-flash"

TRANSCRIPT_DIR = WORKDIR / ".transcripts"
TOOL_RESULTS_DIR = WORKDIR / ".task_outputs" / "tool-results"
MAX_REACTIVE_RETRIES = 1  # 同一次模型请求因输入过长失败时，最多压缩并重试一次。

SHELL = "cmd.exe" if os.name == "nt" else "/bin/sh"

BACKGROUND = BackgroundManager(run_bash_command)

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



# 根据对话历史调用模型，执行它请求的工具，直到这一轮没有工具请求。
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

    parent_tools = TOOLS + [TASK_TOOL]

    parent_handlers = TOOL_HANDLERS.copy()
    parent_handlers["task"] = run_task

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
            response = client.messages.create(
                model=MODEL,
                system=system_prompt,
                messages=messages,
                tools=parent_tools,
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

            handler = parent_handlers.get(block.name)

            try:
                if should_run_background(block.name, block.input):
                    task_id = BACKGROUND.start(block)
                    output = f"后台任务 {task_id} 已启动，结果会在之后的轮次通知。"
                elif handler is None:
                    output = f"未知工具：{block.name}"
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
