from rag.models import Document, DocumentChunk  # 导入原始文档和文档片段的数据结构。


# 根据片段在原文中的起止位置，找出它包含正文的所有 PDF 页码。
def _find_chunk_pages(document: Document, start: int, end: int) -> list[int]:
    page_boundaries = document.metadata.get("page_boundaries")

    # TXT 和 Markdown 没有页码信息。
    if not isinstance(page_boundaries, list):
        return []

    pages = []

    for boundary in page_boundaries:
        # 计算当前页和片段共同覆盖的字符范围。
        overlap_start = max(start, boundary["start_char"])
        overlap_end = min(end, boundary["end_char"])

        if overlap_start < overlap_end:
            pages.append(boundary["page"])

    return pages


# 按固定字符数切分文档，让相邻片段保留部分重复内容，并记录原文位置和页码。
def chunk_document(
    document: Document,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[DocumentChunk]:

    # 检查分块参数是否合法。
    if chunk_size <= 0:
        raise ValueError("片段长度必须大于 0。")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("重叠长度必须大于等于 0，并且小于片段长度。")

    chunks = []
    start = 0
    content_length = len(document.content)

    # 保留文档的公共信息，避免每个片段都带上整份 PDF 的页码表。
    base_metadata = document.metadata.copy()
    base_metadata.pop("page_boundaries", None)

    while start < content_length:
        end = min(start + chunk_size, content_length)
        chunk_content = document.content[start:end]

        # 跳过纯空白片段，保留有效片段原有的空格和换行。
        if chunk_content.strip():
            metadata = base_metadata.copy()
            pages = _find_chunk_pages(document, start, end)

            if pages:
                metadata["pages"] = pages

            chunk_index = len(chunks)

            chunk = DocumentChunk(
                chunk_id=f"{document.document_id}_chunk_{chunk_index:04d}",
                document_id=document.document_id,
                source_type=document.source_type,
                content=chunk_content,
                start_char=start,
                end_char=end,
                metadata=metadata,
            )

            chunks.append(chunk)

        # 已经切到文档末尾，结束循环。
        if end == content_length:
            break

        # 从当前片段末尾往回退一段，作为下一个片段的起点。
        start = end - overlap

    return chunks