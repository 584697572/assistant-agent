from rag.models import RetrievalResult  # 表示每条检索结果，包含片段、分数和排名。


# RRF 的平滑常数，值越大，相邻名次的得分差距越小。
DEFAULT_RRF_K = 60


# 按片段编号合并 BM25 和向量检索的结果，根据两边的排名计算融合分数。
def reciprocal_rank_fusion(
    bm25_results: list[RetrievalResult],
    dense_results: list[RetrievalResult],
    top_k: int = 5,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[RetrievalResult]:

    if top_k <= 0:
        raise ValueError("top_k 必须大于 0。")

    if rrf_k < 0:
        raise ValueError("rrf_k 不能小于 0。")

    fused_scores = {}  # 片段编号对应的累计分数。
    chunks_by_id = {}  # 片段编号对应的原始片段对象。

    # 依次遍历两种检索方式返回的结果。
    for results in (bm25_results, dense_results):
        for result in results:
            chunk_id = result.chunk.chunk_id

            # 第一次遇到这个片段时，初始化分数并保存片段对象。
            if chunk_id not in fused_scores:
                fused_scores[chunk_id] = 0.0
                chunks_by_id[chunk_id] = result.chunk

            # 根据当前排名计算贡献，并累加到融合分数中。
            contribution = 1.0 / (rrf_k + result.rank)
            fused_scores[chunk_id] += contribution

    # 分数高的排在前面，分数相同时按片段编号升序排列。
    def get_sort_key(chunk_id: str) -> tuple[float, str]:
        return -fused_scores[chunk_id], chunk_id

    ranked_ids = sorted(fused_scores, key=get_sort_key)

    top_ids = ranked_ids[:top_k]

    # 根据新的排名重新封装检索结果。
    fused_results = []

    for rank, chunk_id in enumerate(top_ids, start=1):
        result = RetrievalResult(
            chunk=chunks_by_id[chunk_id],
            score=fused_scores[chunk_id],
            rank=rank,
        )

        fused_results.append(result)

    return fused_results


# 综合同一批片段的 RRF 排名和重排排名，返回最终的前 top_k 条结果。
def rank_preserving_rerank_fusion(
    rrf_results: list[RetrievalResult],
    reranked_results: list[RetrievalResult],
    top_k: int = 5,
    fusion_k: int = DEFAULT_RRF_K,
    rrf_weight: float = 1.0,
    reranker_weight: float = 2.0,
) -> list[RetrievalResult]:

    if top_k <= 0 or fusion_k < 0:
        raise ValueError("top_k 必须大于 0，fusion_k 不能小于 0。")

    if rrf_weight < 0 or reranker_weight < 0:
        raise ValueError("排名权重不能为负数。")

    if rrf_weight == 0 and reranker_weight == 0:
        raise ValueError("两个权重不能同时为 0。")

    # 按片段编号保存完整的重排结果，方便后续读取排名和原始分数。
    reranked_by_id = {}

    for result in reranked_results:
        chunk_id = result.chunk.chunk_id
        reranked_by_id[chunk_id] = result

    # 按原来的 RRF 顺序遍历候选片段，计算两份排名的加权分数。
    scores = {}

    for result in rrf_results:
        chunk_id = result.chunk.chunk_id
        rrf_rank = result.rank

        if chunk_id not in reranked_by_id:
            raise ValueError(f"缺少片段 {chunk_id} 的重排结果。")

        reranker_rank = reranked_by_id[chunk_id].rank

        score = rrf_weight / (fusion_k + rrf_rank)
        score += reranker_weight / (fusion_k + reranker_rank)

        scores[chunk_id] = score

    # 按融合分数降序排列，同分时保留原来的 RRF 顺序。
    def get_score(result: RetrievalResult) -> float:
        return scores[result.chunk.chunk_id]

    ranked_results = sorted(rrf_results, key=get_score, reverse=True)

    # 创建最终检索结果，同时保留融合分数和重排模型的原始分数。
    final_results = []

    for rank, result in enumerate(ranked_results[:top_k], start=1):
        chunk_id = result.chunk.chunk_id

        final_result = RetrievalResult(
            chunk=result.chunk,
            score=scores[chunk_id],
            rank=rank,
            reranker_score=reranked_by_id[chunk_id].score,
        )

        final_results.append(final_result)

    return final_results