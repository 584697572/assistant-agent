from agent import agent_loop, create_client

from hooks import trigger_hooks

import threading  # 创建调度线程、停止信号和主循环共用的锁。

from cron_scheduler import (
    consume_cron_queue,
    cron_scheduler_loop,
    load_durable_jobs,
    queue_processor_loop,
    restore_cron_jobs,
)

# 把用户提问和到期任务交给 Agent，交付失败时把任务放回队列。
def run_agent_turn(messages: list, client, question: str | None = None) -> None:
    if question is not None:
        trigger_hooks("UserPromptSubmit", question)

    waiting_for_ack = consume_cron_queue()
    if question is None and not waiting_for_ack:
        return

    previous_messages = messages.copy() if waiting_for_ack else []
    try:
        parts = []
        if question is not None:
            parts.append(question)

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
            if question is not None:
                messages.append({"role": "user", "content": question})
            restore_cron_jobs(waiting_for_ack)

    for block in messages[-1]["content"]:
        if block.type == "text":
            print(block.text)


# 启动终端和定时任务线程，在退出时通知线程停止。
def main() -> None:
    client = create_client()
    messages = []
    agent_lock = threading.Lock()
    stop_event = threading.Event()

    load_durable_jobs()

    # 由队列处理线程调用，复用当前对话历史和模型客户端。
    def run_scheduled_turn() -> None:
        run_agent_turn(messages, client)

    threads = [
        threading.Thread(
            target=cron_scheduler_loop,
            args=(stop_event,),
            name="cron-scheduler",
            daemon=True,
        ),
        threading.Thread(
            target=queue_processor_loop,
            args=(stop_event, agent_lock, run_scheduled_turn),
            name="cron-queue-processor",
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
                run_agent_turn(messages, client, question)
    finally:
        stop_event.set()
        for thread in threads:
            if thread.ident is not None:
                thread.join(timeout=1)


if __name__ == "__main__":
    main()