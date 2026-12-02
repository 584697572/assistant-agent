from agent import agent_loop, create_client

from hooks import trigger_hooks


# 启动终端交互，保存本次对话历史，并把每个问题交给 Agent 处理。
def main() -> None:
    client = create_client()
    messages = []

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

        trigger_hooks("UserPromptSubmit", question)
        messages.append({"role": "user", "content": question})
        agent_loop(messages, client,question)

        for block in messages[-1]["content"]:
            if block.type == "text":
                print(block.text)


if __name__ == "__main__":
    main()