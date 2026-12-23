import json
import os
import logging

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

from semantic_model import normalize_text, SEMANTIC_METRICS, SEMANTIC_CONTEXTS

logger = logging.getLogger(__name__)


def _load_model_settings() -> dict:
    path = os.path.join(os.path.dirname(__file__), "config", "model_settings.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


_MODEL_SETTINGS = _load_model_settings()
EMBED_MODEL_NAME = _MODEL_SETTINGS.get("embedding_model", "intfloat/multilingual-e5-base")


def json_safe(obj):
    return str(obj) if obj else ""


class EmbeddingEngine:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        logger.info("A carregar modelo de embeddings...")
        self.model = SentenceTransformer(model_name)

        logger.info("A construir documentos semânticos...")
        self.metric_documents = self._build_metric_documents()
        self.context_documents = self._build_context_documents()

        self.metric_index = None
        self.metric_labels = []
        self.context_index = None
        self.context_labels = []

        logger.info("A construir índice FAISS de métricas...")
        self._build_metric_faiss_index()

        logger.info("A construir índice FAISS de contextos...")
        self._build_context_faiss_index()

        logger.info("Embedding engine pronto.")

    def _dedup_normalized(self, texts):
        clean = []
        seen = set()
        for t in texts:
            t_norm = normalize_text(str(t))
            if t_norm and t_norm not in seen:
                clean.append(t_norm)
                seen.add(t_norm)
        return clean

    def _build_metric_documents(self):
        documents = {}
        for metric_name, metric_info in SEMANTIC_METRICS.items():
            texts = [
                metric_name,
                metric_info.get("description", ""),
                metric_info.get("base_table", ""),
                metric_info.get("metric_type", ""),
                metric_info.get("default_agg", ""),
                metric_info.get("value_field_sql", ""),
                metric_info.get("expression_sql", ""),
                metric_info.get("metric_filter_sql", ""),
                json_safe(metric_info.get("allowed_contexts", [])),
                json_safe(metric_info.get("classifiers", [])),
                json_safe(metric_info.get("classifier_explanations", [])),
            ]
            texts.extend(metric_info.get("aliases", []))
            texts.extend(metric_info.get("allowed_aggs", []))
            documents[metric_name] = " | ".join(self._dedup_normalized(texts))
        return documents

    def _build_context_documents(self):
        documents = {}
        for ctx_name, ctx_info in SEMANTIC_CONTEXTS.items():
            texts = [
                ctx_name,
                ctx_info.get("description", ""),
                ctx_info.get("table", ""),
                ctx_info.get("status", ""),
                json_safe(ctx_info.get("group_fields", {})),
                json_safe(ctx_info.get("fact_group_fields", {})),
                json_safe(ctx_info.get("classifiers", [])),
                json_safe(ctx_info.get("classifier_explanations", [])),
            ]
            texts.extend(ctx_info.get("aliases", []))
            documents[ctx_name] = " | ".join(self._dedup_normalized(texts))
        return documents

    def _encode_texts(self, texts):
        # Prefixo E5 obrigatório para documentos com multilingual-e5-base
        prefixed = [f"passage: {t}" for t in texts]
        vecs = self.model.encode(prefixed, normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32")

    def _encode_question(self, question: str):
        # Prefixo E5 obrigatório para queries com multilingual-e5-base
        prefixed = f"query: {normalize_text(question)}"
        vec = self.model.encode(prefixed, normalize_embeddings=True)
        return np.asarray([vec], dtype="float32")

    def _build_metric_faiss_index(self):
        labels = list(self.metric_documents.keys())
        texts = [self.metric_documents[label] for label in labels]
        matrix = self._encode_texts(texts)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self.metric_index = index
        self.metric_labels = labels

    def _build_context_faiss_index(self):
        labels = list(self.context_documents.keys())
        texts = [self.context_documents[label] for label in labels]
        matrix = self._encode_texts(texts)
        index = faiss.IndexFlatIP(matrix.shape[1])
        index.add(matrix)
        self.context_index = index
        self.context_labels = labels

    def match_metric(self, question: str, top_k=3):
        q_vec = self._encode_question(question)
        scores, indices = self.metric_index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            metric_name = self.metric_labels[idx]
            results.append({"metric": metric_name, "embedding_score": float(score), "score": float(score)})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    def match_context(self, question: str, top_k=3):
        q_vec = self._encode_question(question)
        scores, indices = self.context_index.search(q_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            ctx_name = self.context_labels[idx]
            results.append({"context": ctx_name, "embedding_score": float(score), "score": float(score)})
        results.sort(key=lambda x: x["score"], reverse=True)
        return results


embedding_engine = EmbeddingEngine()