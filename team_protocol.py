import time  # 记录请求创建时的时间戳。
from dataclasses import dataclass, field  # 定义数据类，并为每个实例生成默认值。

import random  # 从指定范围内随机取一个整数，用于生成请求编号。

import threading  # 创建保护团队请求状态的线程锁。

from message_bus import MessageBus

# 保存一条团队请求的编号、双方身份和处理状态。
@dataclass
class ProtocolState:
    request_id: str
    type: str
    sender: str
    target: str
    status: str
    payload: str
    work_version: int | None = None
    task_id: str | None = None
    created_at: float = field(default_factory=time.time)


# 按请求编号保存团队请求，包括等待回复和已经处理的请求。
pending_requests: dict[str, ProtocolState] = {}

# 保护团队请求的登记、查找和状态更新。
team_lock = threading.RLock()

# 生成一个请求表里还未使用的请求编号。
def new_request_id() -> str:
    for _ in range(100):
        number = random.randint(0, 999999)
        request_id = f"req_{number:06d}"
        if request_id not in pending_requests:
            return request_id

    raise RuntimeError("无法生成可用的团队请求编号。")


# 核对回复与原请求是否匹配，匹配后更新请求状态。
def match_response(
    response_type: str,
    request_id: str,
    approve: bool,
    from_agent: str,
    to_agent: str,
) -> bool:
    with team_lock:
        state = pending_requests.get(request_id)
        if state is None:
            print(f"[团队协议] 找不到请求 {request_id}。")
            return False

        expected_type = {
            "shutdown": "shutdown_response",
            "plan_approval": "plan_approval_response",
        }.get(state.type)

        if response_type != expected_type:
            print(f"[团队协议] 请求 {request_id} 的回复类型不匹配。")
            return False

        if from_agent != state.target or to_agent != state.sender:
            print(f"[团队协议] 请求 {request_id} 的回复双方不匹配。")
            return False

        if state.status != "pending":
            print(f"[团队协议] 请求 {request_id} 已经处理过。")
            return False

        state.status = "approved" if approve else "rejected"

    return True

# 取走 Lead 的待收消息，并用其中的协议回复更新请求状态。
def consume_lead_inbox(bus: MessageBus) -> list[dict]:
    inbox_messages = bus.read_inbox("lead")

    for message in inbox_messages:
        metadata = message.get("metadata", {})
        request_id = metadata.get("request_id")
        message_type = message.get("type", "")

        if request_id and message_type.endswith("_response"):
            match_response(
                response_type=message_type,
                request_id=request_id,
                approve=metadata.get("approve", False),
                from_agent=message.get("from", ""),
                to_agent=message.get("to", ""),
            )

    return inbox_messages


# 把收件箱里的消息整理成一段文本，供 Lead 的模型读取。
def format_team_events(inbox_messages: list[dict]) -> str:
    lines = ["[团队事件]"]

    for message in inbox_messages:
        label = message["type"]
        request_id = message.get("metadata", {}).get("request_id")

        if request_id:
            label += f" request_id={request_id}"

        lines.append(f"[{label}] {message['from']}：{message['content']}")

    return "\n".join(lines)