import random  # 生成团队请求编号中的六位数字。
import threading  # 创建团队状态共用的可重入锁。
import time  # 记录请求创建时的时间戳。
from dataclasses import (
    dataclass,  # 通过字段定义生成请求对象的初始化方法。
    field,  # 让每个新请求在创建时分别获取当前时间。
)

from message_bus import MessageBus  # 从主 Agent 的收件箱取出队友发来的消息。


# 在内存里记录一次退出或计划审批请求，以便核对收到的回复。
@dataclass
class ProtocolState:
    request_id: str  # 请求和回复共用的编号。
    type: str  # 请求类型，shutdown 表示退出，plan_approval 表示审批计划。
    sender: str  # 发起请求的成员。
    target: str  # 应该回复的成员。
    status: str  # 等待回复、已同意或已拒绝。
    payload: str  # 本次请求的具体内容。
    work_version: int | None = None  # 任务分配的版本号，避免旧计划作用到新任务上。
    task_id: str | None = None  # 提交计划时关联的任务编号。
    created_at: float = field(default_factory=time.time)  # 创建请求时的时间戳。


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

        # 每种请求只能接受对应类型的回复。
        response_types = {
            "shutdown": "shutdown_response",
            "plan_approval": "plan_approval_response",
        }
        expected_type = response_types.get(state.type)

        if response_type != expected_type:
            print(f"[团队协议] 请求 {request_id} 的回复类型不匹配。")
            return False

        if from_agent != state.target or to_agent != state.sender:
            print(f"[团队协议] 请求 {request_id} 的回复双方不匹配。")
            return False

        if state.status != "pending":
            print(f"[团队协议] 请求 {request_id} 已经处理过。")
            return False

        if approve:
            state.status = "approved"
        else:
            state.status = "rejected"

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
