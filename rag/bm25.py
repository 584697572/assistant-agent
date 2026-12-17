import re  # 使用正则表达式提取中文、英文、数字和下划线。

import jieba  # 对连续的中文文本进行分词。
from rank_bm25 import BM25Okapi  # 提供 BM25 索引构建和相关性评分功能。

from rag.models import DocumentChunk, RetrievalResult  # 导入文档片段和检索结果的数据结构。


# 将中英文混合文本拆分成供 BM25 使用的词语列表。
def tokenize(text: str) -> list[str]:
    text = text.lower()

    # 提取连续的中文，或者由英文、数字、下划线组成的字符串。
    pieces = re.findall(r"[\u4e00-\u9fff]+|[a-z0-9_]+", text)

    tokens = []

    for piece in pieces:
        if re.fullmatch(r"[\u4e00-\u9fff]+", piece):
            # 将连续的中文交给 jieba 进行分词。
            chinese_words = jieba.lcut(piece)

            for word in chinese_words:
                cleaned_word = word.strip()

                if cleaned_word:
                    tokens.append(cleaned_word)
        else:
            # 英文、数字和代码标识符直接保留。
            tokens.append(piece)

    return tokens


# 对文档片段进行分词并建立 BM25 索引，用于关键词检索。
class BM25Retriever:

    # 保存文档片段，将所有片段分词后建立 BM25 索引。
    def __init__(self, chunks: list[DocumentChunk]):
        self.chunks = chunks.copy()

        # 保存所有文档片段的分词结果。
        tokenized_corpus = []

        for chunk in self.chunks:
            chunk_tokens = tokenize(chunk.content)
            tokenized_corpus.append(chunk_tokens)

        # 至少有一个片段包含有效词语时才建立索引。
        if any(tokenized_corpus):
            self.index = BM25Okapi(tokenized_corpus)
        else:
            self.index = None


    # 检索至少包含一个查询词的片段，按 BM25 分数从高到低返回前 top_k 个。
    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0。")

        if self.index is None:
            return []

        # 对用户问题进行分词。
        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        # 找出至少包含一个查询词的片段下标。
        matched_indices = []

        for index, word_counts in enumerate(self.index.doc_freqs):
            for token in query_tokens:
                if token in word_counts:
                    matched_indices.append(index)
                    break

        if not matched_indices:
            return []

        # 只计算包含查询词的片段的 BM25 分数。
        batch_scores = self.index.get_batch_scores(query_tokens, matched_indices)

        # 将原始片段下标和对应的分数配成键值对，供后续排序和取值。
        scores = dict(zip(matched_indices, batch_scores))

        # 排序时，根据片段下标取出对应的 BM25 分数。
        def get_score(index: int) -> float:
            return float(scores[index])

        matched_indices.sort(key=get_score, reverse=True)

        top_indices = matched_indices[:top_k]

        results = []

        for rank, index in enumerate(top_indices, start=1):
            result = RetrievalResult(
                chunk=self.chunks[index],
                score=float(scores[index]),
                rank=rank,
            )

            results.append(result)

        return results