from pathlib import Path  # 处理文件路径、扩展名和文件读取。

from rag.models import Document  # 将读取到的文件统一封装成文档对象。

from pypdf import PdfReader  # 读取 PDF 文件并提取每一页的文本。


# 读取 TXT 或 Markdown 文件，优先使用 UTF-8，解码失败时再尝试 GBK。
def _read_text_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        return path.read_text(encoding="gbk")


# 逐页读取 PDF，返回完整正文和每一页在正文中的字符范围。
def _read_pdf_file(path: Path) -> tuple[str, list[dict[str, int]]]:
    reader = PdfReader(path)

    page_texts = []
    page_boundaries = []

    position = 0

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text()

        # 某些页面没有可提取的文字，仍然保留页码记录。
        if not text:
            text = ""

        # 页面之间使用两个换行符分隔。
        if page_number > 1:
            position += 2

        start = position
        end = start + len(text)

        page_texts.append(text)

        page_boundaries.append({
            "page": page_number,
            "start_char": start,
            "end_char": end,
        })

        position = end

    content = "\n\n".join(page_texts)

    return content, page_boundaries


# 根据文件类型选择读取方式，将文件内容统一封装成 Document 实例。
def load_document(root_dir: str | Path, file_path: str | Path) -> Document:
    root = Path(root_dir).resolve()
    path = (root / file_path).resolve()

    # 获取文件相对于知识库根目录的路径，同时检查文件是否位于知识库内。
    relative_path = path.relative_to(root).as_posix()

    if not path.is_file():
        raise FileNotFoundError(f"找不到文件：{path}")

    suffix = path.suffix.lower()

    # 所有文件共有的元数据。
    metadata: dict[str, object] = {
        "source_path": relative_path,
        "filename": path.name,
        "file_type": suffix[1:],
    }

    if suffix in (".txt", ".md"):
        content = _read_text_file(path)

    elif suffix == ".pdf":
        content, page_boundaries = _read_pdf_file(path)

        metadata["page_count"] = len(page_boundaries)
        metadata["page_boundaries"] = page_boundaries

    else:
        raise ValueError(f"暂不支持的文件类型：{suffix}")

    return Document(
        document_id=f"file:{relative_path}",
        source_type="file",
        content=content,
        metadata=metadata,
    )