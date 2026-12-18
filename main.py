import threading  # 启动后台线程，用锁串行处理对话，用事件通知线程退出。

from anthropic import APIError  # 模型请求失败时捕获 SDK 抛出的异常。

from agent import (
    BACKGROUND,  # 检查后台命令是否正在运行或已有结果。
    TEAM_BUS,  # 读取主 Agent（Lead）的收件箱。
    agent_loop,  # 运行一轮对话，直到模型给出最终回复。
    create_client,  # 创建本次会话共用的模型客户端。
)
from tools import TASKS  # 查询任务所在的仓库，清理任务绑定的工作目录。
from worktree import worktree_path  # 根据名称找到 Git 工作目录。
from team_protocol import (
    consume_lead_inbox,  # 取走团队消息并更新对应的请求状态。
    format_team_events,  # 把来自队友的消息转成模型能读的文字。
)
from hooks import trigger_hooks  # 在收到用户问题时调用登记的回调函数。
from cron_scheduler import (
    consume_cron_queue,  # 临时取走到点的任务，准备交给模型。
    cron_scheduler_loop,  # 按当前时间检查哪些任务应该入队。
    load_durable_jobs,  # 启动时恢复磁盘上的定时任务。
    queue_processor_loop,  # 有待处理事件且主 Agent 空闲时启动自动回合。
    restore_cron_jobs,  # 请求失败后把未确认的定时任务放回队列。
    has_cron_queue,  # 检查队列里有没有到点的任务。
)
from mcp_tools import (
    MCP_SERVER_CONFIGS,  # 判断当前是否配置了 MCP 服务。
    mcp_clients,  # 退出时逐个关闭已经建立的连接。
)

from agent_core import extract_text  # 从模型回复中提取最终文本。

from context_snapshot import (
    load_context_snapshot,  # 启动时恢复上次保存的上下文。
    save_context_snapshot,  # 每次回合结束后保存当前上下文。
)

# 检查到期任务、团队来信和后台命令结果，判断是否需要自动启动一轮对话。
def has_pending_agent_work() -> bool:
    return (
        has_cron_queue()
        or TEAM_BUS.peek("lead")
        or BACKGROUND.has_ready_results()
    )


# 把用户提问、团队消息和到期任务交给 Lead，定时任务交付失败时将它放回队列。
def run_agent_turn(messages: list, client, question: str | None = None) -> None:
    parts = []
    if question is not None:
        trigger_hooks("UserPromptSubmit", question)
        parts.append(question)

    team_events = consume_lead_inbox(TEAM_BUS)
    if team_events:
        parts.append(format_team_events(team_events))

    incoming_request = "\n\n".join(parts)
    waiting_for_ack = consume_cron_queue()
    if not incoming_request and not waiting_for_ack:
        if not BACKGROUND.has_ready_results():
            return

        parts.append("后台任务已结束，请根据随附的通知继续处理。")

    # 收到首次回复后，agent_loop 会清空 waiting_for_ack。这里只备份消息列表，不复制每个内容块。
    previous_messages = []
    if waiting_for_ack:
        previous_messages = messages.copy()

    try:
        for job in waiting_for_ack:
            parts.append(f"[定时任务 {job.id}]\n{job.prompt}")

        active_request = "\n\n".join(parts)
        messages.append({"role": "user", "content": active_request})

        agent_loop(
            messages, client, active_request, waiting_for_ack=waiting_for_ack
        )
    finally:
        # 若定时任务仍未确认，恢复原列表，保留用户和队友的新消息，再把任务放回队列。
        if waiting_for_ack:
            messages[:] = previous_messages
            if incoming_request:
                messages.append({"role": "user", "content": incoming_request})
            restore_cron_jobs(waiting_for_ack)

    # 主 Agent 正常完成本次回合后，保存最新上下文。
    try:
        save_context_snapshot(messages)
    except (OSError, TypeError, ValueError) as error:
        print(f"[上下文] 快照保存失败：{error}")

    # 提取主 Agent 的最终回答并打印到终端。
    answer = extract_text(messages[-1]["content"])

    if answer:
        print(answer)

# 处理用户手动输入的 worktree 清理命令。
def handle_worktree_command(question: str) -> bool:
    parts = question.split()
    if not parts or parts[0] != "/remove_worktree":
        return False

    if len(parts) != 2:
        print("用法：/remove_worktree <名称>")
        return True

    name = parts[1]
    try:
        path = worktree_path(TASKS.workdir, name)
        if BACKGROUND.has_running_command_in(path):
            print(f"worktree {name} 还有后台命令在运行，请等它结束。")
            return True

        print(TASKS.remove_worktree(name))
    except (OSError, ValueError) as error:
        print(f"清理失败：{error}")

    return True


# 启动终端、事件处理线程和定时调度线程，退出时通知线程停止并关闭 MCP 连接。
def main() -> None:
    client = create_client()

    # 启动时恢复上次保存的上下文。
    try:
        messages = load_context_snapshot()
    except (OSError, ValueError) as error:
        print(f"[上下文] 快照读取失败，已停止启动：{error}")
        return

    if messages:
        print(f"[上下文] 已恢复 {len(messages)} 条消息。")

    # 用户输入和自动事件共用同一份历史，每次只允许一个线程运行主 Agent。
    agent_lock = threading.Lock()
    stop_event = threading.Event()

    load_durable_jobs()

    # 由队列线程运行自动回合，收到停止信号后跳过新回合。
    def run_scheduled_turn() -> None:
        if stop_event.is_set():
            return

        run_agent_turn(messages, client)

    # 一个线程接收待处理事件，另一个线程定期检查哪些任务已经到点。
    threads = [
        threading.Thread(
            target=queue_processor_loop,
            args=(stop_event, agent_lock, run_scheduled_turn),
            kwargs={"has_pending_work": has_pending_agent_work},
            name="agent-event-processor",
            daemon=True,
        ),
        threading.Thread(
            target=cron_scheduler_loop,
            args=(stop_event,),
            name="cron-scheduler",
            daemon=True,
        ),
    ]

    try:
        for thread in threads:
            thread.start()

        print("Agent 已启动，输入「退出」结束对话。")

        while True:
            try:
                # 等待输入时不占用 agent_lock，后台收到新消息仍能调用主 Agent。
                question = input("你：").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break

            if question == "退出":
                break

            if not question:
                continue

            with agent_lock:
                if handle_worktree_command(question):
                    continue

                try:
                    run_agent_turn(messages, client, question)
                except APIError as error:
                    print(f"[模型请求失败] {type(error).__name__}：{error}")
    finally:
        stop_event.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=1)

        if MCP_SERVER_CONFIGS:
            with agent_lock:
                for name, connection in mcp_clients.items():
                    try:
                        connection.close()
                    except Exception as error:
                        print(f"关闭 MCP 服务 {name} 失败：{error}")

                mcp_clients.clear()


if __name__ == "__main__":
    main()
