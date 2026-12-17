from dataclasses import dataclass, field  # 自动生成类的初始化方法，并为实例提供独立的默认字段值。


# 表示一份待检索的原始内容，例如一篇文档、一轮对话或一次工具输出。
@dataclass
class Document:
    document_id: str  # 原始记录的唯一编号。
    source_type: str  # 来源类型，例如 file、turn、tool_result。
    content: str  # 用于分块的完整正文。
    metadata: dict[str, object] = field(default_factory=dict)  # 文件路径、会话编号等附加信息。


# 表示从原始内容中切分出来的片段，作为检索和排序的基本单位。
@dataclass
class DocumentChunk:
    chunk_id: str  # 片段的唯一编号。
    document_id: str  # 所属原始记录的编号。
    source_type: str  # 原始记录的来源类型。
    content: str  # 当前片段的正文。
    start_char: int  # 片段在原文中的起始位置，包含该位置。
    end_char: int  # 片段在原文中的结束位置，不包含该位置。
    metadata: dict[str, object] = field(default_factory=dict)  # 页码、标题、工具名等附加信息。


# 表示一次检索中命中的片段、当前得分、排名以及重排模型的原始分数。
@dataclass
class RetrievalResult:
    chunk: DocumentChunk  # 命中的文档片段。
    score: float  # 当前检索或排序步骤给出的分数。
    rank: int  # 当前排名，从 1 开始。
    reranker_score: float | None = None  # 重排模型的原始相关性分数。