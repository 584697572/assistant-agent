import numpy as np  # 计算向量相似度，并按分数排序。

from rag.embedding import EmbeddingModel  # 将文档片段和用户问题转换成向量。
from rag.models import DocumentChunk, RetrievalResult  # 表示待检索的片段和检索结果。


# 使用 NumPy 比较问题向量与全部片段向量，找出最相关的片段。
class DenseRetriever:

    # 保存片段和模型，已有对应的向量矩阵时直接复用。
    def __init__(
        self,
        chunks: list[DocumentChunk],
        model: EmbeddingModel,
        embeddings: np.ndarray | None = None,
    ):
        self.chunks = chunks.copy()
        self.model = model

        # 没有现成的向量矩阵时，计算所有片段的向量。
        if embeddings is None:
            texts = []

            for chunk in self.chunks:
                texts.append(chunk.content)

            embeddings = self.model.encode(texts)

        # 矩阵的每一行必须对应一个片段。
        if embeddings.ndim != 2 or embeddings.shape[0] != len(self.chunks):
            raise ValueError("向量矩阵必须是二维数组，且行数必须等于片段数量。")

        self.embeddings = embeddings


    # 计算问题与各片段的相似度，按分数从高到低返回前 top_k 个片段。
    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0。")

        if not query.strip() or not self.chunks:
            return []

        # 将用户问题转换成向量，取出第一行。
        query_vector = self.model.encode([query])[0]

        # 两边的向量都已归一化，点积就是余弦相似度。
        scores = self.embeddings @ query_vector

        # 按分数从高到低排列片段下标，同分时保留原顺序。
        indices = np.argsort(-scores, kind="stable")
        top_indices = indices[:top_k]

        results = []

        for rank, index in enumerate(top_indices, start=1):
            result = RetrievalResult(
                chunk=self.chunks[index],
                score=float(scores[index]),
                rank=rank,
            )

            results.append(result)

        return results