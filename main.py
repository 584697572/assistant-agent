from agent import BACKGROUND, TEAM_BUS, agent_loop, create_client
from tools import TASKS
from worktree import worktree_path
from team_protocol import consume_lead_inbox, format_team_events

from hooks import trigger_hooks

import threading  # 创建调度线程、停止信号和主循环共用的锁。

from cron_scheduler import (
    consume_cron_queue,
    cron_scheduler_loop,
    load_durable_jobs,
    queue_processor_loop,
    restore_cron_jobs,
    has_cron_queue,
)

from mcp_tools import MCP_SERVER_CONFIGS, mcp_clients

# 判断是否有到期定时任务，或者 Lead 的收件箱里有新消息。
def has_pending_agent_work() -> bool:
    return has_cron_queue() or TEAM_BUS.peek("lead")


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
        return

    previous_messages = messages.copy() if waiting_for_ack else []
    try:
        for job in waiting_for_ack:
            parts.append(f"[定时任务 {job.id}]\n{job.prompt}")

        active_request = "\n\n".join(parts)
        messages.append({"role": "user", "content": active_request})

        agent_loop(
            messages, client, active_request, waiting_for_ack=waiting_for_ack
        )
    finally:
        if waiting_for_ack:
            messages[:] = previous_messages
            if incoming_request:
                messages.append({"role": "user", "content": incoming_request})
            restore_cron_jobs(waiting_for_ack)

    for block in messages[-1]["content"]:
        if block.type == "text":
            print(block.text)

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



# 启动终端和定时任务线程，在退出时通知线程停止。
def main() -> None:
    client = create_client()
    messages = []
    agent_lock = threading.Lock()
    stop_event = threading.Event()

    load_durable_jobs()

    # 由队列线程运行自动回合，收到停止信号后跳过新回合。
    def run_scheduled_turn() -> None:
        if stop_event.is_set():
            return

        run_agent_turn(messages, client)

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
                run_agent_turn(messages, client, question)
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