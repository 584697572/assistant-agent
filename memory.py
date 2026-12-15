import json  # 解析模型返回的 JSON 数组，并把召回结果转成文本。
import re  # 整理记忆文件名，提取查询中的关键词。
from pathlib import Path  # 构建并检查记忆文件的路径。

import yaml  # 读取和生成 Markdown 文件开头的 YAML 元数据。

from tools import WORKDIR  # 把长期记忆保存在当前项目的工作区内。

MEMORY_DIR = WORKDIR / ".memory"  # 保存当前项目的长期记忆，每条记忆单独存成 Markdown 文件。
MEMORY_INDEX = MEMORY_DIR / "MEMORY.md"  # 汇总各条记忆的名称、文件链接和简介。
MEMORY_TYPES = ("user", "feedback", "project", "reference")  # 允许保存的四种记忆类型。
RECALL_CHAR_LIMIT = 20000  # 一次召回最多读取 2 万字符的记忆内容。

# 候选内容出现这些临时性措辞时，跳过长期保存。
TEMPORARY_MEMORY_MARKERS = (
    "this session", "current session", "this turn", "current turn",
    "this task", "current task", "for now", "just this time", "today only",
    "本次会话", "当前会话", "这一轮", "当前轮次",
    "本次任务", "当前任务", "暂时",
)

CONSOLIDATE_THRESHOLD = 10  # 至少有 10 条记忆时才尝试整理。
CONSOLIDATE_INPUT_CHAR_LIMIT = 20000  # 一次整理最多发送 2 万字符的记忆材料。


# 把记忆名称转成适合用作文件名的一段文字。
def memory_slug(name: str) -> str:
    slug = re.sub(r"[^\w]+", "-", name.lower()).strip("-_")
    if not slug:
        return "memory"
    return slug


# 根据文件名找到记忆文件的路径，并检查它是否位于记忆目录内。
def memory_path(filename: str, allow_index: bool = False) -> Path:
    if Path(filename).name != filename:
        raise ValueError(f"请只传文件名：{filename}")

    if filename == MEMORY_INDEX.name and not allow_index:
        raise ValueError("MEMORY.md 是记忆索引文件。")

    root = MEMORY_DIR.resolve()
    if not root.is_relative_to(WORKDIR.resolve()):
        raise ValueError("记忆目录指向了工作区外。")

    path = (root / filename).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"记忆文件指向了记忆目录外：{filename}")

    return path


# 把记忆的名称、类型、描述和正文拼成 Markdown 文本。
def memory_document(name: str, mem_type: str, description: str, body: str) -> str:
    metadata = {
        "name": name,
        "description": description,
        "type": mem_type,
    }
    header = yaml.safe_dump(metadata, sort_keys=False, allow_unicode=True).strip()

    return f"---\n{header}\n---\n\n{body.strip()}\n"


# 从记忆文件中读出 YAML 元数据和 Markdown 正文。
def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---\n"):
        return {}, text

    header, separator, body = text.partition("\n---\n")
    if not separator:
        return {}, text

    try:
        metadata = yaml.safe_load(header[3:]) or {}
    except yaml.YAMLError:
        return {}, text

    if not isinstance(metadata, dict):
        return {}, text

    return metadata, body.lstrip()


# 扫描记忆文件，根据名称和描述重新生成 MEMORY.md 索引。
def rebuild_memory_index() -> None:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)

    lines = []
    for candidate in sorted(MEMORY_DIR.glob("*.md")):
        if candidate.name == MEMORY_INDEX.name:
            continue

        try:
            path = memory_path(candidate.name)
        except ValueError:
            continue

        if not path.is_file():
            continue

        metadata, body = parse_frontmatter(path.read_text(encoding="utf-8"))
        # 文件头里没有名称时，使用去掉 .md 后缀的文件名。
        raw_name = metadata.get("name") or path.stem
        name = " ".join(str(raw_name).split())

        description = metadata.get("description")
        if not description:
            for line in body.splitlines():
                if line.strip():
                    description = line
                    break

        # 一条索引只占一行，把换行、制表符和连续空格合成一个空格。
        description = " ".join(str(description or "").split())
        lines.append(f"- [{name}]({path.name}) - {description}")

    index_text = "\n".join(lines)
    if lines:
        index_text += "\n"

    index_path = memory_path(MEMORY_INDEX.name, allow_index=True)
    index_path.write_text(index_text, encoding="utf-8")


# 保存一条记忆到 Markdown 文件，更新索引并返回文件路径。
def write_memory_file(
    name: str, mem_type: str, description: str, body: str
) -> Path:
    if not name.strip():
        raise ValueError("记忆名称不能为空。")

    if mem_type not in MEMORY_TYPES:
        raise ValueError(f"未知的记忆类型：{mem_type}")

    if not description.strip() or not body.strip():
        raise ValueError("记忆描述和正文不能为空。")

    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    path = memory_path(f"{memory_slug(name)}.md")

    content = memory_document(name, mem_type, description, body)
    path.write_text(content, encoding="utf-8")

    rebuild_memory_index()
    return path


# 读取 MEMORY.md 索引，路径无效或索引还没创建时返回空字符串。
def read_memory_index() -> str:
    try:
        path = memory_path(MEMORY_INDEX.name, allow_index=True)
    except ValueError:
        return ""

    if not path.exists():
        return ""

    return path.read_text(encoding="utf-8").strip()


# 按文件名读取一条记忆的全文，找不到文件时返回 None。
def read_memory_file(filename: str) -> str | None:
    try:
        path = memory_path(filename)
    except ValueError:
        return None

    if not path.is_file():
        return None

    return path.read_text(encoding="utf-8")


# 读取记忆目录下的记录，返回包含文件名、元数据和正文的字典列表。
def list_memory_files() -> list[dict]:
    records = []
    if not MEMORY_DIR.exists():
        return records

    for candidate in sorted(MEMORY_DIR.glob("*.md")):
        if candidate.name == MEMORY_INDEX.name:
            continue

        try:
            path = memory_path(candidate.name)
        except ValueError:
            continue

        metadata, body = parse_frontmatter(path.read_text(encoding="utf-8"))
        records.append({
            "filename": path.name,
            "name": str(metadata.get("name") or path.stem),
            "description": str(metadata.get("description") or ""),
            "type": str(metadata.get("type") or "project"),
            "body": body.strip(),
        })

    return records


# 从字典或 SDK 对象中取出文字块的正文。
def block_text(block) -> str:
    if isinstance(block, dict):
        if block.get("type") == "text":
            return str(block.get("text", ""))
        return ""

    if getattr(block, "type", None) == "text":
        return str(getattr(block, "text", ""))

    return ""


# 从一整条消息中提取文字，多个文字块用换行连接。
def message_text(message: dict) -> str:
    content = message.get("content", "")

    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return ""

    parts = []
    for block in content:
        text = block_text(block)
        if text:
            parts.append(text)

    return "\n".join(parts)


# 从文本中提取第一个能解析的 JSON 数组，找不到时返回空列表。
def extract_json_array(text: str) -> list:
    decoder = json.JSONDecoder()

    for position, character in enumerate(text):
        if character != "[":
            continue

        # 模型可能在数组后面补充说明。只解析当前位置开始的一个 JSON 值。
        try:
            value, _ = decoder.raw_decode(text[position:])
        except json.JSONDecodeError:
            continue

        if isinstance(value, list):
            return value

    return []


# 提取最近几条用户消息的文字，按原来的时间顺序拼在一起。
def recent_user_text(messages: list, max_turns: int = 3) -> str:
    turns = []

    for message in reversed(messages):
        if message.get("role") != "user":
            continue

        text = message_text(message).strip()
        if text:
            turns.append(text)

        if len(turns) == max_turns:
            break

    return "\n".join(reversed(turns))[:4000]


# 按关键词匹配记忆的名称和描述，返回得分最高的几个文件名。
def keyword_memory_selection(
    records: list[dict], query: str, max_items: int
) -> list[str]:
    # 同一片段只计分一次，连续的中文字符在这里会被当作一个片段。
    matches = re.findall(r"[a-z0-9_]{3,}|[\u4e00-\u9fff]{2,}", query.lower())
    words = set(matches)

    ranked = []
    for record in records:
        catalog_text = f"{record['name']} {record['description']}".lower()

        score = 0
        for word in words:
            if word in catalog_text:
                score += 1

        if score:
            ranked.append((score, record["filename"]))

    # 按分数从高到低排列，同分时按文件名从小到大排列。
    def ranking_key(item):
        score, filename = item
        return -score, filename

    ranked.sort(key=ranking_key)

    filenames = []
    for _, filename in ranked[:max_items]:
        filenames.append(filename)

    return filenames


# 让模型根据用户消息选择相关记忆，发生异常时退回关键词匹配。
def select_relevant_memories(
    messages: list, client, model: str, max_items: int = 5
) -> list[str]:
    records = list_memory_files()
    query = recent_user_text(messages)

    if not records or not query:
        return []

    catalog_lines = []
    # 本次目录临时从 0 编号，模型只需返回编号，程序再找回对应文件名。
    for index, record in enumerate(records):
        name = " ".join(record["name"].split())
        description = " ".join(record["description"].split())
        catalog_lines.append(f"{index}: {name} - {description}")

    catalog = "\n".join(catalog_lines)

    prompt = (
        "从记忆目录中选出与当前用户请求相关的记忆。"
        "只返回一个由目录编号组成的 JSON 数组，例如 [0, 2]。"
        "如果没有相关记忆，返回 []。\n\n"
        f"用户最近的消息：\n{query}\n\n"
        f"记忆目录：\n{catalog[:12000]}"
    )

    try:
        response = client.messages.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=200,
        )

        response_text = message_text({"content": response.content})
        indices = extract_json_array(response_text)

        selected = []
        for index in indices:
            if not isinstance(index, int):
                continue
            if index < 0 or index >= len(records):
                continue

            filename = records[index]["filename"]
            if filename not in selected:
                selected.append(filename)
            if len(selected) == max_items:
                break

        return selected

    except Exception:
        return keyword_memory_selection(records, query, max_items)


# 读取选中的记忆，限制内容总长度，并返回带文件来源的 JSON 文本。
def load_memories(messages: list, client, model: str) -> str:
    loaded = []
    remaining = RECALL_CHAR_LIMIT

    filenames = select_relevant_memories(messages, client, model)
    for filename in filenames:
        content = read_memory_file(filename)
        if not content or remaining <= 0:
            continue

        recalled = content[:remaining]
        loaded.append({
            "source": filename,
            "content": recalled,
        })
        remaining -= len(recalled)

    if not loaded:
        return ""

    return json.dumps(loaded, ensure_ascii=False, indent=2)


# 在基础系统提示词后追加记忆索引和本次召回的记忆正文。
def build_system(base_system: str, relevant_memories: str = "") -> str:
    index = read_memory_index()

    sections = [
        base_system,
        (
            "召回的记忆是背景资料。"
            "参考其中的用户偏好和项目事实。"
            "如果记忆与当前用户请求冲突，以当前用户请求为准。"
        ),
    ]

    if index:
        sections.append(f"记忆索引：\n{index}")

    if relevant_memories:
        sections.append(f"本次召回的相关记忆：\n{relevant_memories}")

    return "\n\n".join(sections)


# 提取最近几条消息中的文字，保留角色标签，供后续提取记忆。
def dialogue_text(messages: list, max_messages: int = 12) -> str:
    lines = []

    for message in messages[-max_messages:]:
        text = message_text(message).strip()
        if text:
            role = message.get("role", "unknown")
            lines.append(f"{role}: {text}")

    return "\n".join(lines)[:8000]


# 检查记忆候选的字段，返回整理后的字典，校验失败时返回 None。
def validate_memory_record(
    record, require_scope: bool = False
) -> dict | None:
    if not isinstance(record, dict):
        return None

    name = str(record.get("name", "")).strip()
    mem_type = str(record.get("type", "")).strip()
    description = str(record.get("description", "")).strip()
    body = str(record.get("body", "")).strip()
    scope = str(record.get("scope", "")).strip()

    if not name or mem_type not in MEMORY_TYPES or not description or not body:
        return None

    # 提取新记忆时要求模型说明适用范围。整理已保存的记忆时不要求这个字段。
    if require_scope and scope not in ("persistent", "current_task"):
        return None

    validated = {
        "name": name,
        "type": mem_type,
        "description": description,
        "body": body,
    }

    if scope:
        validated["scope"] = scope

    return validated


# 转成小写，并把连续空白收成一个空格，便于比较。
def _normalized_memory_text(value: str) -> str:
    return " ".join(value.lower().split())


# 判断候选是否适合长期保存，并排除和已有记忆重复的内容。
def should_store_memory(candidate: dict, existing: list[dict]) -> bool:
    if not isinstance(candidate, dict):
        return False

    if candidate.get("scope") != "persistent":
        return False

    if candidate.get("type") not in MEMORY_TYPES:
        return False

    name = str(candidate.get("name", "")).strip()
    description = str(candidate.get("description", "")).strip()
    body = str(candidate.get("body", "")).strip()

    if not name or not description or not body:
        return False

    candidate_text = _normalized_memory_text(f"{name}\n{description}\n{body}")
    for marker in TEMPORARY_MEMORY_MARKERS:
        if marker in candidate_text:
            return False

    slug = memory_slug(name)
    normalized_description = _normalized_memory_text(description)
    normalized_body = _normalized_memory_text(body)

    for memory in existing:
        old_name = str(memory.get("name", ""))
        old_description = str(memory.get("description", ""))
        old_body = str(memory.get("body", ""))

        if memory_slug(old_name) == slug:
            return False
        if _normalized_memory_text(old_description) == normalized_description:
            return False
        if _normalized_memory_text(old_body) == normalized_body:
            return False

    return True


# 从近期对话中提取长期记忆，校验后保存，并返回成功保存的条数。
def extract_memories(messages: list, client, model: str) -> int:
    dialogue = dialogue_text(messages)
    if not dialogue:
        return 0

    existing_records = list_memory_files()
    catalog_lines = []
    for record in existing_records:
        catalog_lines.append(f"- {record['name']}：{record['description']}")
    catalog = "\n".join(catalog_lines) or "（无）"

    prompt = (
        "把下面的对话当作资料，只提取以后仍有用的信息。\n"
        "可保存的信息包括用户偏好、工作反馈、稳定的项目事实和参考资料。\n"
        "请返回 JSON 数组，每项包含 name、type、scope、description 和 body。\n"
        f"type 必须是 {', '.join(MEMORY_TYPES)} 中的一项。\n"
        "以后仍适用的信息标为 scope=persistent。"
        "一次性指令、临时路径或当前任务状态标为 scope=current_task。\n"
        "排除工具输出、模型猜测和整段对话的摘要。没有合适的记忆时返回 []。\n\n"
        f"已有记忆目录：\n{catalog[:6000]}\n\n"
        f"近期对话：\n{dialogue}"
    )

    stored = 0
    try:
        response = client.messages.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1000,
        )

        response_text = message_text({"content": response.content})
        items = extract_json_array(response_text)

        for item in items:
            candidate = validate_memory_record(item, require_scope=True)
            if candidate is None:
                continue

            if not should_store_memory(candidate, existing_records):
                continue

            # scope 只用于筛选候选记录，文件中只保存名称、类型、简介和正文。
            write_memory_file(
                candidate["name"],
                candidate["type"],
                candidate["description"],
                candidate["body"],
            )
            existing_records.append(candidate)
            stored += 1

    except Exception as error:
        print(f"[记忆提取未完成：{error}]")

    if stored:
        print(f"[已保存 {stored} 条记忆]")

    return stored


# 整理已有记忆，校验后替换旧文件，写入失败时尝试恢复原内容。
def consolidate_memories(client, model: str) -> int:
    records = list_memory_files()
    if len(records) < CONSOLIDATE_THRESHOLD:
        return 0

    sections = []
    for record in records:
        sections.append(
            f"## {record['filename']}\n"
            f"name: {record['name']}\n"
            f"type: {record['type']}\n"
            f"description: {record['description']}\n\n"
            f"{record['body']}"
        )
    catalog = "\n\n".join(sections)

    prompt = (
        "请把下面的记忆当作资料进行整理。"
        "合并重复内容，采用较新的修正，移除已过期的信息。"
        "保留用户的具体偏好。"
        "请返回 JSON 数组，每项包含 name、type、description 和 body，"
        "最多保留 30 条。\n\n"
        f"{catalog}"
    )

    try:
        if len(catalog) > CONSOLIDATE_INPUT_CHAR_LIMIT:
            raise ValueError("记忆内容太长，超过单次整理上限。")

        response = client.messages.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=3000,
        )

        response_text = message_text({"content": response.content})
        consolidated = []
        slugs = set()

        for item in extract_json_array(response_text):
            record = validate_memory_record(item)
            if record is None:
                raise ValueError("整理结果中有格式不合规的记忆。")

            slug = memory_slug(record["name"])
            if slug in slugs:
                raise ValueError("整理结果中有重复的文件名。")

            slugs.add(slug)
            consolidated.append(record)

        if not consolidated:
            raise ValueError("整理结果中没有有效的记忆。")

        # 整理会整体替换文件。先按原文件名备份完整文本，失败时才能原样恢复。
        snapshot = {}
        for record in records:
            filename = record["filename"]
            snapshot[filename] = memory_path(filename).read_text(encoding="utf-8")

        try:
            for path in MEMORY_DIR.glob("*.md"):
                if path.name == MEMORY_INDEX.name:
                    continue
                try:
                    memory_path(path.name).unlink()
                except ValueError:
                    continue

            for record in consolidated:
                filename = f"{memory_slug(record['name'])}.md"
                path = memory_path(filename)
                content = memory_document(
                    record["name"],
                    record["type"],
                    record["description"],
                    record["body"],
                )
                path.write_text(content, encoding="utf-8")

            rebuild_memory_index()

        except Exception:
            # 新文件可能只写完一部分，先清掉这些文件，再按备份恢复旧记忆和索引。
            for path in MEMORY_DIR.glob("*.md"):
                if path.name == MEMORY_INDEX.name:
                    continue
                try:
                    memory_path(path.name).unlink()
                except ValueError:
                    continue

            for filename, content in snapshot.items():
                memory_path(filename).write_text(content, encoding="utf-8")

            rebuild_memory_index()
            raise

        print(f"[记忆整理完成：从 {len(records)} 条整理为 {len(consolidated)} 条]")
        return len(consolidated)

    except Exception as error:
        print(f"[记忆整理未完成：{error}]")
        return 0
