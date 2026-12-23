from sentence_transformers import SentenceTransformer
import logging

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self, model_name: str, normalize: bool = True):
        self.model = SentenceTransformer(model_name)
        self.normalize = normalize
        self._is_e5 = "e5" in model_name.lower()
        logger.info("Embedder inicializado com o modelo %s (e5=%s).", model_name, self._is_e5)

    def embed_data(self, data: list):
        logger.info("Iniciando vetorização de %d chunks...", len(data))
        texts = [f"passage: {t}" for t in data] if self._is_e5 else data
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=self.normalize,
            batch_size=64,
            show_progress_bar=False,
        )
        logger.info("Vetorização concluída para %d chunks.", len(data))
        return embeddings

    def embed_query(self, query: str):
        text = f"query: {query}" if self._is_e5 else query
        return self.model.encode(
            [text],
            normalize_embeddings=self.normalize,
        )[0]