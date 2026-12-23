import logging
import time

from config import RAGConfig, config
from db_loader import DBLoader
from embedder import Embedder
from vector_store import VectorStore
from retriever import Retriever
from llm_responder import LLMResponder
from evaluation_recorder import build_evaluation_record, append_evaluation_record

logger = logging.getLogger(__name__)

SCENARIO_NAME = "C3"


def _ms_since(start: float) -> int:
    return int(round((time.perf_counter() - start) * 1000))


class RAGPipeline:
    def __init__(self, db_loader: DBLoader, cfg: RAGConfig = config):
        self.cfg = cfg
        self.db_loader = db_loader
        self._embedder = None
        self._store = None
        self._retriever = None
        self._responder = None
        self._ready = False

    def setup(self, force_reload: bool = False) -> None:
        logger.info("── RAG Pipeline: setup() ──────────────────────────────")

        self._embedder = Embedder(
            model_name=self.cfg.embedding.model_name,
            normalize=self.cfg.embedding.normalize,
        )
        self._store = VectorStore(cfg=self.cfg)

        loaded = False
        if not force_reload:
            loaded = self._store.load()

        if not loaded:
            chunks = self.db_loader.load_all()
            logger.info("Total de chunks carregados: %d", len(chunks))

            if not chunks:
                raise RuntimeError("Não foi possível carregar chunks da base de dados.")

            texts = [chunk.text for chunk in chunks]
            vectors = self._embedder.embed_data(texts)

            self._store.build(chunks, vectors)
            self._store.save()
        else:
            logger.info("Warm start — índice carregado de cache.")

        self._retriever = Retriever(self._embedder, self._store, self.cfg)
        self._responder = LLMResponder(self.cfg)
        self._ready = True

        logger.info("Pipeline pronto. %d chunks indexados.", self._store.size)

    def ask(self, query: str):
        if not self._ready:
            raise RuntimeError("Chama setup() primeiro.")

        logger.info("Pergunta recebida: %s", query)

        total_start = time.perf_counter()
        timings_ms = {}

        step_start = time.perf_counter()
        retrieval = self._retriever.retrieve(query)
        timings_ms["retrieval_ms"] = _ms_since(step_start)

        step_start = time.perf_counter()
        response = self._responder.respond(retrieval)
        timings_ms["llm_generation_ms"] = _ms_since(step_start)
        timings_ms["db_execution_ms"] = None
        timings_ms["total_ms"] = _ms_since(total_start)

        token_counts = getattr(self._responder, "last_token_counts", {}) or {}

        record = build_evaluation_record(
            scenario=SCENARIO_NAME,
            question=query,
            retrieval=retrieval,
            response=response,
            model_name=response.model,
            token_counts=token_counts,
            timings_ms=timings_ms,
        )

        eval_path = append_evaluation_record(record)
        logger.info("Registo de avaliação guardado em: %s", eval_path)

        return response

    def retrieve_only(self, query: str):
        if not self._ready:
            raise RuntimeError("Chama setup() primeiro.")
        return self._retriever.retrieve(query)

    def reload(self) -> None:
        self.setup(force_reload=True)

    def stats(self) -> dict:
        if not self._ready:
            return {"ready": False}
        return {"ready": True, **self._store.stats()}
