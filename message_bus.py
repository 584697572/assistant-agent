import re  # 检查成员名称是否符合格式。
from pathlib import Path  # 拼接和解析收件箱路径。
import json  # 把消息字典转换成 JSON 文本。
import threading  # 用锁保护收件箱，并通知正在等待消息的线程。
import time  # 记录消息发送的时间戳。


# 成员名允许使用字母、数字、下划线和连字符，长度为 1 到 64。
VALID_AGENT_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# 判断成员名是否符合收件箱的命名规则。
def is_valid_agent_name(name: str) -> bool:
    return VALID_AGENT_NAME.fullmatch(name) is not None


# 每个成员对应一个 JSONL 收件箱。消息保存在磁盘上，线程通过条件变量等待新消息。
class MessageBus:
    # 保存收件箱目录，并创建读写共用的锁和消息通知对象。
    def __init__(self, mailbox_dir: Path) -> None:
        self.mailbox_dir = mailbox_dir.resolve()
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)

    # 根据成员名得到收件箱路径，并确认它仍在收件箱目录内。
    def _path(self, agent: str) -> Path:
        if not is_valid_agent_name(agent):
            raise ValueError(f"无效的收件箱名称：{agent}")

        path = (self.mailbox_dir / f"{agent}.jsonl").resolve()
        if not path.is_relative_to(self.mailbox_dir):
            raise ValueError(f"收件箱路径超出目录范围：{agent}")

        return path

    # 把一条消息追加到收件人的文件，并通知等待消息的线程。
    def send(
        self,
        from_agent: str,
        to_agent: str,
        content: str,
        msg_type: str = "message",
        metadata: dict | None = None,
    ) -> None:
        message = {
            "from": from_agent,
            "to": to_agent,
            "content": content,
            "type": msg_type,
            "ts": time.time(),
            "metadata": metadata or {},
        }

        with self._changed:
            inbox = self._path(to_agent)
            self.mailbox_dir.mkdir(parents=True, exist_ok=True)
            with inbox.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(message, ensure_ascii=True) + "\n")
            # 所有成员共用这个通知对象，唤醒后每个成员只检查自己的收件箱。
            self._changed.notify_all()

    # 在调用方持锁时读出收件箱中的全部消息，并删除已读文件。
    def _read_unlocked(self, agent: str) -> list[dict]:
        inbox = self._path(agent)
        if not inbox.exists():
            return []

        messages = []
        with inbox.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    messages.append(json.loads(line))

        inbox.unlink()
        return messages

    # 拿到收件箱的锁后，取走指定成员的待收消息。
    def read_inbox(self, agent: str) -> list[dict]:
        with self._lock:
            return self._read_unlocked(agent)

    # 检查指定成员的收件箱里有没有待收消息。
    def peek(self, agent: str) -> bool:
        with self._lock:
            inbox = self._path(agent)
            return inbox.exists() and inbox.stat().st_size > 0

    # 等待指定成员的消息并取走，超时后返回空列表。
    def wait_for_messages(
        self,
        agent: str,
        timeout: float | None = None,
    ) -> list[dict]:
        if timeout is None:
            deadline = None
        else:
            deadline = time.monotonic() + timeout

        with self._changed:
            while not self.peek(agent):
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return []

                # 等待时暂时释放锁，发送方才能写信。被唤醒后重新拿锁并检查收件箱。
                self._changed.wait(remaining)

            return self._read_unlocked(agent)
