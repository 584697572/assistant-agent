import numpy as np  # 为已经计算好的向量矩阵标注类型。

from rag.bm25 import BM25Retriever  # 按关键词检索片段。
from rag.dense import DenseRetriever  # 按向量相似度检索片段。
from rag.embedding import EmbeddingModel  # 将文本转换为向量。
from rag.fusion import reciprocal_rank_fusion  # 合并关键词和向量检索的排名。
from rag.fusion import rank_preserving_rerank_fusion  # 合并 RRF 排名和重排排名。
from rag.models import DocumentChunk, RetrievalResult  # 表示输入片段和检索结果。
from rag.reranker import Reranker  # 根据问题和片段正文重新打分。


# 组织关键词检索、向量检索、两次排名融合和模型重排。
class HybridRetriever:

    # 用同一批片段建立两个检索器，复用外部传入的向量模型和重排器。
    def __init__(
        self,
        chunks: list[DocumentChunk],
        embedding_model: EmbeddingModel,
        reranker: Reranker,
        embeddings: np.ndarray | None = None,
    ):
        self.bm25_retriever = BM25Retriever(chunks)

        self.dense_retriever = DenseRetriever(
            chunks=chunks,
            model=embedding_model,
            embeddings=embeddings,
        )

        self.reranker = reranker


    # 从两路检索结果中选出候选片段，重排并融合后返回前 top_k 条。
    def search(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> list[RetrievalResult]:

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0。")

        if candidate_k < top_k:
            raise ValueError("candidate_k 不能小于 top_k。")

        if not query.strip():
            return []

        # 1. 根据关键词匹配程度选出候选片段。
        bm25_results = self.bm25_retriever.search(query, top_k=candidate_k)

        # 2. 根据向量相似度选出另一批候选片段。
        dense_results = self.dense_retriever.search(query, top_k=candidate_k)

        # 3. 合并两份排名，去重后最多保留 candidate_k 个片段。
        rrf_results = reciprocal_rank_fusion(
            bm25_results,
            dense_results,
            top_k=candidate_k,
        )

        if not rrf_results:
            return []

        # 4. 对全部候选片段重新打分，保留每个片段的重排名次。
        reranked_results = self.reranker.rerank(
            query=query,
            candidates=rrf_results,
            top_k=len(rrf_results),
        )

        # 5. 综合 RRF 排名和重排名次，返回最终的前 top_k 条结果。
        return rank_preserving_rerank_fusion(
            rrf_results,
            reranked_results,
            top_k=top_k,
        )