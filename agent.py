import os
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

from tools import TOOLS, TOOL_HANDLERS
from hooks import trigger_hooks


MODEL = "deepseek-flash"

SHELL = "cmd.exe" if os.name == "nt" else "/bin/sh"

SYSTEM = (
    f"你是一个编程助手，当前工作目录是 {Path.cwd()}。\n"
    f"根据任务选择合适的工具。有对应的文件工具时，优先使用文件工具。使用 {SHELL} 的语法。\n"
    "开始多步骤任务前，先用 todo_write 列出计划，并在执行过程中更新待办状态。\n"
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
def agent_loop(messages: list, client: Anthropic) -> None:
    round_number = 0
    rounds_since_todo = 0
    while True:
        round_number +=1
        print(f"第{round_number}轮：")
        response = client.messages.create(
            model=MODEL,
            system=SYSTEM,
            messages=messages,
            tools=TOOLS,
            max_tokens=8000,
        )
        messages.append({"role": "assistant", "content": response.content})

        tool_calls = []

        for block in response.content:
            if block.type == "tool_use":
                tool_calls.append(block)    

        if not tool_calls:
            follow_up = trigger_hooks("Stop", messages)

            if follow_up:
                messages.append({"role": "user", "content": follow_up})
                continue

            return

        results = []
        used_todo = False
        for block in tool_calls:
            blocked = trigger_hooks("PreToolUse", block)

            if blocked:
                results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(blocked),
                })
                continue

            handler = TOOL_HANDLERS.get(block.name)

            try:
                if handler is None:
                    output = f"未知工具：{block.name}"
                else:
                    output = handler(**block.input)
            except Exception as error:
                output = f"工具执行失败：{error}"

            trigger_hooks("PostToolUse", block, output)
            
            if block.name == "todo_write":
                used_todo = True
            print(f"工具结果{str(output)[:20]}")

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
                "text": "<reminder>请更新待办列表。</reminder>",
            })
            rounds_since_todo = 0

        messages.append({"role": "user", "content": results})
