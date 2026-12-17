import numpy as np  # 将模型返回的分数整理成一维数组。

from rag.models import RetrievalResult  # 接收融合结果，并封装重排后的结果。


# 默认使用的重排模型。
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-base"


# 将问题和每个候选片段配对，用重排模型重新打分。
class Reranker:

    # 保存模型名称，也可以直接传入已经创建好的模型实例。
    def __init__(self, model_name: str = DEFAULT_RERANKER_MODEL, model=None):
        self.model_name = model_name
        self.model = model

    # 第一次需要重排时加载模型，后续调用复用同一个实例。
    def _get_model(self):
        if self.model is None:
            from sentence_transformers import CrossEncoder  # 联合读取两段文本，预测相关性。

            self.model = CrossEncoder(self.model_name)

        return self.model


    # 按问题与正文的相关性重新排名，最多返回 top_k 条结果。
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int = 5,
    ) -> list[RetrievalResult]:

        if top_k <= 0:
            raise ValueError("top_k 必须大于 0。")

        if not query.strip() or not candidates:
            return []

        # 每个候选片段与同一个问题组成一对。
        pairs = []

        for result in candidates:
            text_pair = [query, result.chunk.content]
            pairs.append(text_pair)

        # 加载模型并对每一对文本进行打分。
        model = self._get_model()
        scores = model.predict(pairs, show_progress_bar=False)

        # 将模型返回的分数统一转换为一维数组。
        scores = np.asarray(scores, dtype=float).reshape(-1)

        if len(scores) != len(candidates):
            raise ValueError("重排分数数量与候选片段数量不一致。")

        # 按候选片段的原始下标取出对应的重排分数。
        def get_score(index: int) -> float:
            return float(scores[index])

        ranked_indices = sorted(range(len(scores)), key=get_score, reverse=True)

        top_indices = ranked_indices[:top_k]

        # 创建新的检索结果，保留原来的 RRF 排名供后续融合使用。
        reranked_results = []

        for rank, index in enumerate(top_indices, start=1):
            result = RetrievalResult(
                chunk=candidates[index].chunk,
                score=float(scores[index]),
                rank=rank,
            )

            reranked_results.append(result)

        return reranked_results