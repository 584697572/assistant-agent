import json  # 负责 JSON 数据的序列化与反序列化。
from hashlib import sha256  # 计算 SHA-256 哈希值。
from pathlib import Path  # 处理缓存文件路径及文件读写。

from rag.models import Document, DocumentChunk, RetrievalResult  # 原始文档、文档片段和检索结果。
import numpy as np  # 从磁盘恢复向量矩阵，并检查矩阵的形状。

from dataclasses import asdict  # 将数据类实例转换成字典。
from tempfile import TemporaryDirectory  # 创建临时目录，使用结束后自动清理。

from rag.chunker import chunk_document  # 将新增或修改的文档重新分块。
from rag.embedding import EmbeddingModel  # 为新增或修改的文档片段计算向量。

from rag.hybrid import HybridRetriever  # 负责执行完整的混合检索流程。
from rag.reranker import Reranker  # 对候选片段进行语义重排。

from copy import deepcopy  # 深拷贝对象及其内部的嵌套对象，避免共享可修改的数据。

from threading import Lock  # 创建线程互斥锁，防止多个线程同时更新同一份缓存。

# 缓存结构或分块、向量化规则发生不兼容的变化时，手动增加版本号。
CACHE_VERSION = 1


# 所有检索引擎共用的建库锁，防止多个线程同时更新索引。
_BUILD_LOCK = Lock()


# 各检索引擎共用的向量模型，首次计算向量时加载。
SHARED_EMBEDDING_MODEL = EmbeddingModel()

# 各检索引擎共用的重排模型，首次执行重排时加载。
SHARED_RERANKER = Reranker()

# 创建一份空的索引清单，记录本次建库的配置，后续逐份填入文档信息。
def _create_manifest(
    embedding_model_name: str,
    chunk_size: int,
    overlap: int,
) -> dict:
    return {
        "config": {
            "version": CACHE_VERSION,
            "embedding_model": embedding_model_name,
            "chunk_size": chunk_size,
            "overlap": overlap,
        },
        "documents": {},
    }


# 根据文档的来源类型、正文和元数据计算哈希值，用于判断文档是否发生变化。
def _document_hash(document: Document) -> str:
    data = {
        "source_type": document.source_type,
        "content": document.content,
        "metadata": document.metadata,
    }

    text = json.dumps(data, ensure_ascii=False, sort_keys=True)

    encoded = text.encode("utf-8")

    return sha256(encoded).hexdigest()


# 分批读取缓存文件，计算整个文件的 SHA-256 哈希值。
def _file_hash(path: Path) -> str:
    digest = sha256()

    with path.open("rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            digest.update(block)

    return digest.hexdigest()



# 读取 chunks.json，将每条片段记录恢复成 DocumentChunk 实例。
def _load_chunks(path: Path) -> list[DocumentChunk]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("chunks.json 的最外层必须是数组。")

    chunks = []

    for item in data:
        chunk = DocumentChunk(**item)
        chunks.append(chunk)

    return chunks


# 检查清单记录的片段范围是否越界、重叠、遗漏或属于其他文档。
def _validate_chunk_layout(
    documents: dict,
    chunks: list[DocumentChunk],
) -> None:

    if not isinstance(documents, dict):
        raise ValueError("索引清单中的 documents 必须是字典。")

    covered_count = 0

    for document_id, info in documents.items():
        if not isinstance(info, dict):
            raise ValueError(f"{document_id} 的索引记录格式错误。")

        start = info.get("chunk_start")
        count = info.get("chunk_count")

        if type(start) is not int or type(count) is not int:
            raise ValueError(f"{document_id} 的起始下标和片段数量必须是整数。")

        end = start + count

        if start < 0 or count < 0 or end > len(chunks):
            raise ValueError(f"{document_id} 的片段范围无效。")

        # 检查这个范围内的每个片段是否真的属于当前文档。
        for index in range(start, end):
            if chunks[index].document_id != document_id:
                raise ValueError(f"下标 {index} 的片段不属于 {document_id}。")

        covered_count += count

    if covered_count != len(chunks):
        raise ValueError("索引清单没有覆盖全部片段。")


    # 读取并校验旧缓存，成功时返回清单、片段和向量矩阵，缓存不可用时返回 None。
def _load_cache(
    cache_dir: Path,
    expected_config: dict,
) -> tuple[dict, list[DocumentChunk], np.ndarray] | None:

    manifest_path = cache_dir / "manifest.json"
    chunks_path = cache_dir / "chunks.json"
    embeddings_path = cache_dir / "embeddings.npy"

    try:
        # 先读取索引清单，检查建库配置是否一致。
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        if not isinstance(manifest, dict):
            return None

        if manifest.get("config") != expected_config:
            return None

        # 检查片段文件的哈希值是否与保存时一致。
        if _file_hash(chunks_path) != manifest["chunks_file_sha256"]:
            return None

        # 恢复片段实例，并检查片段布局。
        chunks = _load_chunks(chunks_path)
        _validate_chunk_layout(manifest["documents"], chunks)

        # 检查向量文件的哈希值是否与保存时一致。
        if _file_hash(embeddings_path) != manifest["embeddings_file_sha256"]:
            return None

        # 从磁盘恢复向量矩阵。
        with embeddings_path.open("rb") as file:
            embeddings = np.load(file, allow_pickle=False)

        # 每个片段对应一行，每行的列数应与保存时的向量维度一致。
        expected_shape = (len(chunks), manifest["embedding_dimension"])

        if not isinstance(embeddings, np.ndarray):
            return None

        if embeddings.shape != expected_shape:
            return None

        return manifest, chunks, embeddings

    except (OSError, ValueError, TypeError, KeyError, EOFError):
        return None


# 保存片段、向量矩阵和索引清单，三个文件都写完后再依次替换正式文件。
def _save_cache(
    cache_dir: Path,
    manifest: dict,
    chunks: list[DocumentChunk],
    embeddings: np.ndarray,
) -> None:

    if embeddings.ndim != 2 or embeddings.shape[0] != len(chunks):
        raise ValueError("向量矩阵必须是二维数组，且行数必须等于片段数量。")

    cache_dir.mkdir(parents=True, exist_ok=True)

    # 在缓存目录内创建临时目录，退出 with 时自动清理。
    with TemporaryDirectory(dir=cache_dir) as temp_dir:
        temp_path = Path(temp_dir)

        chunks_tmp = temp_path / "chunks.json"
        embeddings_tmp = temp_path / "embeddings.npy"
        manifest_tmp = temp_path / "manifest.json"

        # 将每个 DocumentChunk 实例转换成字典，写入 JSON 文件。
        with chunks_tmp.open("w", encoding="utf-8") as file:
            json.dump(chunks, file, default=asdict, ensure_ascii=False)

        # 以 NumPy 的二进制格式保存向量矩阵。
        with embeddings_tmp.open("wb") as file:
            np.save(file, embeddings, allow_pickle=False)

        # 在清单副本中补充两个文件的哈希值和向量维度。
        saved_manifest = manifest.copy()

        saved_manifest["chunks_file_sha256"] = _file_hash(chunks_tmp)
        saved_manifest["embeddings_file_sha256"] = _file_hash(embeddings_tmp)
        saved_manifest["embedding_dimension"] = embeddings.shape[1]

        # 将完整的索引清单写入临时文件。
        with manifest_tmp.open("w", encoding="utf-8") as file:
            json.dump(saved_manifest, file, ensure_ascii=False, indent=2)

        # 先替换数据文件，最后替换记录它们哈希值的清单。
        chunks_tmp.replace(cache_dir / "chunks.json")
        embeddings_tmp.replace(cache_dir / "embeddings.npy")
        manifest_tmp.replace(cache_dir / "manifest.json")


# 复用未变化的文档，只为新增或修改的文档重新分块并计算向量。
def _build_index(
    documents: list[Document],
    embedding_model: EmbeddingModel,
    cache_dir: Path,
    chunk_size: int = 500,
    overlap: int = 100,
) -> tuple[list[DocumentChunk], np.ndarray]:

    manifest = _create_manifest(embedding_model.model_name, chunk_size, overlap)

    # 计算当前每份文档的哈希值，同一个库内不允许出现重复的文档编号。
    hashes = {}

    for document in documents:
        document_id = document.document_id

        if document_id in hashes:
            raise ValueError(f"文档编号重复：{document_id}")

        hashes[document_id] = _document_hash(document)

    # 尝试读取与当前建库配置一致的缓存。
    cache = _load_cache(cache_dir, manifest["config"])

    old_hashes = {}

    if cache is not None:
        old_manifest, old_chunks, old_embeddings = cache

        old_documents = old_manifest["documents"]

        for document_id, info in old_documents.items():
            old_hashes[document_id] = info.get("sha256")

        # 文档编号和哈希值全部相同，直接复用，不重新保存。
        if hashes == old_hashes:
            return old_chunks, old_embeddings

    chunks = []
    embedding_parts = []

    for document in documents:
        document_id = document.document_id

        if cache is not None and old_hashes.get(document_id) == hashes[document_id]:

            # 文档未变化，按相同的下标范围取出旧片段和旧向量。
            info = old_documents[document_id]

            start = info["chunk_start"]
            end = start + info["chunk_count"]

            doc_chunks = old_chunks[start:end]
            doc_embeddings = old_embeddings[start:end]

        else:
            # 新增或修改的文档，需要重新分块和向量化。
            doc_chunks = chunk_document(document, chunk_size, overlap)

            texts = []

            for chunk in doc_chunks:
                texts.append(chunk.content)

            doc_embeddings = embedding_model.encode(texts)

        # 先记录这份文档在新列表中的起点，再追加片段。
        manifest["documents"][document_id] = {
            "sha256": hashes[document_id],
            "chunk_start": len(chunks),
            "chunk_count": len(doc_chunks),
        }

        chunks.extend(doc_chunks)

        if doc_chunks:
            embedding_parts.append(doc_embeddings)

    # 按文档顺序把各份向量矩阵逐行拼接起来。
    if embedding_parts:
        embeddings = np.concatenate(embedding_parts, axis=0)
    else:
        embeddings = np.empty((0, 0), dtype=np.float32)

    _save_cache(cache_dir, manifest, chunks, embeddings)

    return chunks, embeddings


# 统一管理一个文档库的索引构建、缓存复用和混合检索。
class RetrievalEngine:

    # 保存缓存目录、共享模型和分块参数，暂时不建立索引。
    def __init__(
        self,
        cache_dir: str | Path,
        embedding_model: EmbeddingModel,
        reranker: Reranker,
        chunk_size: int = 500,
        overlap: int = 100,
    ):
        self.cache_dir = Path(cache_dir).resolve()
        self.embedding_model = embedding_model
        self.reranker = reranker
        self.chunk_size = chunk_size
        self.overlap = overlap

        self.retriever: HybridRetriever | None = None

    # 获取当前缓存目录的建库锁，完成索引更新后再释放。
    def build(self, documents: list[Document]) -> None:
        with _BUILD_LOCK:
            chunks, embeddings = _build_index(
                documents=documents,
                embedding_model=self.embedding_model,
                cache_dir=self.cache_dir,
                chunk_size=self.chunk_size,
                overlap=self.overlap,
            )

            self.retriever = HybridRetriever(
                chunks=chunks,
                embedding_model=self.embedding_model,
                reranker=self.reranker,
                embeddings=embeddings,
            )

    # 使用混合检索器查询，返回独立的检索结果副本，避免外部修改内部索引。
    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievalResult]:

        if self.retriever is None:
            raise RuntimeError("请先调用 build() 建立索引。")

        results = self.retriever.search(
            query=query,
            top_k=top_k,
            candidate_k=candidate_k,
        )

        return deepcopy(results)


# 使用共享模型创建检索引擎，每个引擎拥有独立的缓存目录和检索索引。
def create_retrieval_engine(cache_dir: Path) -> RetrievalEngine:
    return RetrievalEngine(
        cache_dir=cache_dir,
        embedding_model=SHARED_EMBEDDING_MODEL,
        reranker=SHARED_RERANKER,
    )