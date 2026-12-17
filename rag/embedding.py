import numpy as np  # 用于存储向量矩阵以及进行向量运算。


# 默认使用的中文向量模型。
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"


# 将文档片段和用户问题转换成向量，供不同的检索流程共用。
class EmbeddingModel:

    # 记录模型名称，等第一次需要计算向量时再加载模型。
    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL):
        self.model_name = model_name
        self.encoder = None

    # 首次调用时加载模型，后续调用复用同一个模型实例。
    def _get_encoder(self):
        if self.encoder is None:
            from sentence_transformers import SentenceTransformer  # 加载并运行文本向量模型。

            self.encoder = SentenceTransformer(self.model_name)

        return self.encoder


    # 将一批文本按输入顺序转换为向量矩阵，每一行对应一条文本。
    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        encoder = self._get_encoder()

        vectors = encoder.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return vectors