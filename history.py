import json  # 将历史记录转换为 JSON 字符串，或解析已有的历史记录。
import uuid  # 为每次用户提问或自动事件生成唯一的回合编号。

from datetime import datetime  # 获取消息产生的时间。
from pathlib import Path  # 管理历史记录的存储路径。

from rag.models import Document, RetrievalResult  # 表示历史文档和检索命中的结果。

from rag.engine import create_retrieval_engine  # 使用共享模型创建历史记忆检索引擎。




# 存放原始历史对话记录的目录。
HISTORY_DIR = Path.cwd() / "history"

# 当前正在追加写入的历史记录文件。
HISTORY_PATH = HISTORY_DIR / "history.jsonl"

# 存放历史记录的片段、向量矩阵和索引清单。
HISTORY_CACHE_DIR = Path.cwd() / ".rag_cache" / "history"

# 单个历史文件的消息数量阈值。
HISTORY_MESSAGE_LIMIT = 1000

# 创建历史记忆检索引擎，与知识库共享向量模型和重排模型。
HISTORY_ENGINE = create_retrieval_engine(HISTORY_CACHE_DIR)


# 将字典或 SDK 内容块统一转换为可以写入 JSON 的字典。
def serialize_block(block) -> dict:
    if isinstance(block, dict):
        return block

    return block.model_dump(mode="json", exclude_none=True)


# 将一条消息转换为可以写入 JSON 文件的字典。
def serialize_message(message: dict) -> dict:
    role = message["role"]
    content = message["content"]

    # 普通用户提问的内容可能直接是字符串。
    if isinstance(content, str):
        return {
            "role": role,
            "content": content,
        }

    # 将内容块列表中的每个块转换为字典。
    blocks = []

    for block in content:
        blocks.append(serialize_block(block))

    return {
        "role": role,
        "content": blocks,
    }


# 当前历史文件达到消息数量阈值时，将其重命名为独立的归档文件。
def rotate_history() -> None:
    if not HISTORY_PATH.exists():
        return

    count = 0
    ends_with_newline = True

    # 按字节读取，避免最后一个中文字符写入不完整时解码失败。
    with HISTORY_PATH.open("rb") as file:
        for line in file:
            ends_with_newline = line.endswith(b"\n")

            if line.strip():
                count += 1

    # 未达到数量上限且文件正常结束时，继续使用当前文件。
    if count < HISTORY_MESSAGE_LIMIT and ends_with_newline:
        return

    # 查找现有归档文件中的最大编号。
    max_index = 0

    for path in HISTORY_DIR.glob("history_*.jsonl"):
        number = path.stem.removeprefix("history_")

        if number.isdigit():
            max_index = max(max_index, int(number))

    # 使用下一个编号生成归档文件路径。
    archive_path = HISTORY_DIR / f"history_{max_index + 1:06d}.jsonl"

    HISTORY_PATH.rename(archive_path)


# 每次开始处理新问题或自动事件时，检查历史文件并生成回合编号。
def start_history_turn() -> str:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)

    rotate_history()

    return uuid.uuid4().hex


# 将一条消息追加到历史文件，记录所属回合和产生时间。
def append_history(turn_id: str, message: dict) -> None:
    record = {
        "turn_id": turn_id,
        "timestamp": datetime.now().astimezone().isoformat(),
        "message": serialize_message(message),
    }

    line = json.dumps(record, ensure_ascii=False)

    with HISTORY_PATH.open("a", encoding="utf-8") as file:
        file.write(line + "\n")


# 按归档顺序获取全部历史文件，当前正在写入的文件放在最后。
def list_history_files() -> list[Path]:
    files = []

    for path in HISTORY_DIR.glob("history_*.jsonl"):
        number = path.stem.removeprefix("history_")

        if number.isdigit() and path.is_file():
            files.append(path)

    files.sort()

    if HISTORY_PATH.is_file():
        files.append(HISTORY_PATH)

    return files


# 读取单个历史文件，按回合编号分组，跳过异常中断造成的残缺末行。
def read_history_turns(path: Path) -> dict[str, list[dict]]:
    turns = {}

    with path.open("rb") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except (json.JSONDecodeError, UnicodeDecodeError):
                # 正常换行的记录出现错误时，保留异常，避免掩盖数据损坏。
                if line.endswith(b"\n"):
                    raise

                print(f"[历史记录] {path.name} 第 {line_number} 行不完整，已跳过。")
                continue

            turn_id = record["turn_id"]

            if turn_id not in turns:
                turns[turn_id] = []

            turns[turn_id].append(record)

    return turns


# 提取一个完整回合中的用户请求和模型最终回答，构建对话文档。
def build_turn_document(records: list[dict]) -> Document | None:
    if not records:
        return None

    # 获取当前回合的基本信息。
    turn_id = records[0]["turn_id"]
    timestamp = records[0]["timestamp"]

    # 获取第一条消息和最后一条消息。
    first_message = records[0]["message"]
    last_message = records[-1]["message"]

    # 检查当前回合是否包含用户请求和模型回复。
    if first_message["role"] != "user":
        return None

    if last_message["role"] != "assistant":
        return None

    # 当前项目中的初始用户请求以字符串形式保存。
    question = first_message["content"]

    if not isinstance(question, str) or not question.strip():
        return None

    # 提取模型最终回答中的所有文本块。
    text_parts = []

    for block in last_message["content"]:
        # 如果仍然包含工具调用，说明当前回合尚未完成。
        if block["type"] == "tool_use":
            return None

        if block["type"] == "text":
            text_parts.append(block["text"])

    answer = "\n".join(text_parts).strip()

    if not answer:
        return None

    # 将用户请求和最终回答组合成一份可检索的文档。
    content = f"用户请求：\n{question}\n\n模型回答：\n{answer}"

    return Document(
        document_id=f"turn_{turn_id}",
        source_type="turn",
        content=content,
        metadata={
            "turn_id": turn_id,
            "timestamp": timestamp,
        },
    )


# 匹配一个回合中的工具请求与执行结果，每次工具调用生成一份独立文档。
def build_tool_documents(records: list[dict]) -> list[Document]:
    documents = []
    tool_calls = {}

    for record in records:
        turn_id = record["turn_id"]
        timestamp = record["timestamp"]
        message = record["message"]
        content = message["content"]

        # 普通字符串消息中不包含工具调用块。
        if not isinstance(content, list):
            continue

        for block in content:

            # 遇到工具请求时，以工具调用 ID 为键保存请求块。
            if block["type"] == "tool_use":
                tool_calls[block["id"]] = block
                continue

            # 跳过文本块、思考块等其他类型的内容块。
            if block["type"] != "tool_result":
                continue

            # 根据工具结果中的 ID 查找对应的工具请求。
            tool_use_id = block["tool_use_id"]
            tool_call = tool_calls.pop(tool_use_id, None)

            if tool_call is None:
                continue

            tool_name = tool_call["name"]

            # 跳过历史检索工具自身的结果，避免重复索引已召回的历史内容。
            if tool_name in ("search_history", "read_tool_result"):
                continue

            tool_input = json.dumps(tool_call["input"], ensure_ascii=False)
            tool_output = block["content"]

            # 将工具请求和结果组合成可检索的正文。
            document_content = (
                f"工具名称：{tool_name}\n"
                f"输入参数：{tool_input}\n"
                f"执行结果：\n{tool_output}"
            )

            document = Document(
                document_id=f"tool_{turn_id}_{tool_use_id}",
                source_type="tool_result",
                content=document_content,
                metadata={
                    "turn_id": turn_id,
                    "timestamp": timestamp,
                    "tool_name": tool_name,
                    "tool_use_id": tool_use_id,
                },
            )

            documents.append(document)

    return documents


# 提取一个回合中的后台任务通知，每条通知生成一份独立文档。
def build_notification_documents(records: list[dict]) -> list[Document]:
    documents = []

    for record in records:
        turn_id = record["turn_id"]
        timestamp = record["timestamp"]
        message = record["message"]
        content = message["content"]

        # 后台任务通知由 Harness 以 user 消息的形式写入。
        if message["role"] != "user":
            continue

        # 跳过普通字符串形式的用户请求。
        if not isinstance(content, list):
            continue

        for block in content:

            # 后台任务通知属于文本块。
            if block["type"] != "text":
                continue

            text = block["text"].strip()

            # 通过通知标记排除其他类型的文本。
            if not text.startswith("<task_notification>"):
                continue

            # 为当前回合中的每条通知分配独立的文档编号。
            index = len(documents) + 1

            document = Document(
                document_id=f"notification_{turn_id}_{index}",
                source_type="notification",
                content=text,
                metadata={
                    "turn_id": turn_id,
                    "timestamp": timestamp,
                },
            )

            documents.append(document)

    return documents


# 将一个回合中的对话、工具调用和后台通知统一转换为文档列表。
def build_history_documents(records: list[dict]) -> list[Document]:
    documents = []

    # 添加对话文档。
    turn_document = build_turn_document(records)

    if turn_document is not None:
        documents.append(turn_document)

    # 添加工具调用文档。
    tool_documents = build_tool_documents(records)
    documents.extend(tool_documents)

    # 添加后台任务通知文档。
    notification_documents = build_notification_documents(records)
    documents.extend(notification_documents)

    return documents


# 遍历全部历史文件，逐个回合构建文档，返回完整的历史文档列表。
def load_history_documents() -> list[Document]:
    documents = []

    # 获取全部历史文件，包括已归档文件和当前文件。
    files = list_history_files()

    for path in files:

        # 读取当前文件，按照回合编号对历史记录进行分组。
        turns = read_history_turns(path)

        # 将每个回合的历史记录转换为文档。
        for records in turns.values():
            turn_documents = build_history_documents(records)
            documents.extend(turn_documents)

    return documents


# 读取全部历史文档，建立或更新历史记忆索引。
def refresh_history_index() -> None:
    documents = load_history_documents()

    HISTORY_ENGINE.build(documents)


# 将历史检索结果整理为包含来源类型、时间、回合编号和正文的文本。
def format_history_results(results: list[RetrievalResult]) -> str:
    sections = []

    # 将内部使用的文档类型转换为便于模型理解的中文名称。
    source_names = {
        "turn": "历史对话",
        "tool_result": "工具执行记录",
        "notification": "后台任务通知",
    }

    for index, result in enumerate(results, start=1):
        chunk = result.chunk
        metadata = chunk.metadata

        # 获取当前片段的来源类型和历史记录信息。
        source = source_names.get(chunk.source_type, chunk.source_type)
        turn_id = metadata["turn_id"]
        timestamp = metadata["timestamp"]

        # 构建当前检索结果的标题。
        header = (
            f"[历史记录 {index}]\n"
            f"类型：{source}\n"
            f"时间：{timestamp}\n"
            f"回合编号：{turn_id}"
        )

        # 提供工具名称和调用编号，方便后续精确读取原始结果。
        if chunk.source_type == "tool_result":
            tool_name = metadata["tool_name"]
            tool_use_id = metadata["tool_use_id"]

            header += f"\n工具名称：{tool_name}"
            header += f"\n工具调用编号：{tool_use_id}"

        sections.append(f"{header}\n{chunk.content}")

    return "\n\n".join(sections)


# 根据查询内容检索历史对话、工具执行记录和后台任务通知。
def run_search_history(query: str) -> str:
    query = query.strip()

    if not query:
        return "历史检索问题不能为空。"

    # 更新历史记忆索引，复用已有片段和向量。
    refresh_history_index()

    # 调用公共检索引擎进行混合检索和重排。
    results = HISTORY_ENGINE.search(query)

    if not results:
        return "未找到相关历史记录。"

    # 将检索结果整理为主 Agent 可以直接阅读的文本。
    return format_history_results(results)


# 根据回合编号和工具调用编号，查找历史中保存的工具结果原文。
def find_tool_output(turn_id: str, tool_use_id: str) -> str | None:
    for path in reversed(list_history_files()):
        records = read_history_turns(path).get(turn_id)

        if records is None:
            continue

        for record in records:
            message = record["message"]
            content = message["content"]

            # 工具结果只存在于包含内容块列表的 user 消息中。
            if message["role"] != "user" or not isinstance(content, list):
                continue

            for block in content:
                if block["type"] != "tool_result":
                    continue

                # 找到对应的工具结果，直接返回原文。
                if block["tool_use_id"] == tool_use_id:
                    return block["content"]

        # 同一回合只保存在一个文件里，找到回合后无需再查其他文件。
        return None

    return None


# 按字符分段返回指定工具的历史输出，提示模型下一段从哪里开始。
def run_read_tool_result(
    turn_id: str,
    tool_use_id: str,
    offset: int = 0,
    limit: int = 2000,
) -> str:
    if offset < 0 or not 1 <= limit <= 2000:
        return "offset 不能为负数，limit 必须在 1 到 2000 之间。"

    output = find_tool_output(turn_id, tool_use_id)

    if output is None:
        return "未找到对应的工具结果，请核对回合编号和工具调用编号。"

    total = len(output)

    if offset >= total:
        return f"工具结果共 {total} 个字符，从当前位置起没有内容。"

    # 确保读取范围不超过原始输出的长度。
    end = min(offset + limit, total)

    header = f"共 {total} 个字符，本次读取第 {offset + 1} 到 {end} 个字符。"

    # 如果还有剩余内容，告诉模型下一段的起始位置。
    if end < total:
        header += f"下一段请传入 offset={end}。"

    return f"{header}\n{output[offset:end]}"