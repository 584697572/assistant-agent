import json  # 在 Python 消息列表和 JSON 文本之间转换。
from pathlib import Path  # 定位快照文件，读写和替换文件。

from history import serialize_block  # 将 SDK 返回的内容块转换成字典。


# 只保留主 Agent 最近一次完成回合后的上下文。
SNAPSHOT_PATH = Path.cwd() / ".context.json"


# 将当前上下文保存到临时文件，写完后再替换旧快照。
def save_context_snapshot(messages: list) -> None:
    text = json.dumps(messages, default=serialize_block, ensure_ascii=False)

    temporary = SNAPSHOT_PATH.with_name(".context.json.tmp")

    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(SNAPSHOT_PATH)
    finally:
        temporary.unlink(missing_ok=True)


# 启动时读取上次保存的上下文，首次启动时返回空列表。
def load_context_snapshot() -> list:
    try:
        text = SNAPSHOT_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        return []

    messages = json.loads(text)

    if not isinstance(messages, list):
        raise ValueError("上下文快照的最外层必须是列表。")

    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("快照中的每条消息都必须是字典。")

        if message.get("role") not in ("user", "assistant"):
            raise ValueError("快照中的消息角色无效。")

        if not isinstance(message.get("content"), (str, list)):
            raise ValueError("快照中的消息内容必须是字符串或列表。")

    return messages