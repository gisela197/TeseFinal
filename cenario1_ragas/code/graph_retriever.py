import json
import logging
import os
import networkx as nx

from embedding_engine import embedding_engine
from question_normalizer import normalizer
from semantic_model import (
    SEMANTIC_CONTEXTS,
    SEMANTIC_METRICS,
    BASE_TABLE_CONTEXT_JOINS,
    build_subgraph_from_signals,
    find_context_candidates,
    find_metric_candidates,
)

GRAPH_PATH = os.environ.get(
    "CENARIO1_GRAPH_PATH",
    os.path.join(os.path.dirname(__file__), "data", "graph.json")
)

retriever_logger = logging.getLogger("retriever")

W_METRIC_LEXICAL = 0.55
W_METRIC_EMBEDDING = 0.45
W_CONTEXT_LEXICAL = 0.60
W_CONTEXT_EMBEDDING = 0.40
MIN_CONTEXT_SCORE = 0.30


def load_graph():
    with open(GRAPH_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return nx.node_link_graph(data)


def compute_retrieval_security_score(signal_subgraph: dict) -> float:
    signal_subgraph = signal_subgraph or {}
    score = 1.0
    if not signal_subgraph:
        score -= 0.30
    if not signal_subgraph.get("metric_name"):
        score -= 0.25
    if not signal_subgraph.get("base_table"):
        score -= 0.20
    if len(signal_subgraph.get("tables", [])) > 4:
        score -= 0.10
    return round(max(score, 0.0), 3)


def _metric_candidate(metric_name: str) -> dict:
    metric_info = SEMANTIC_METRICS.get(metric_name, {})
    return {
        "metric_name": metric_name,
        "score": 0.0,
        "lexical_score": 0.0,
        "embedding_score": 0.0,
        "base_table": metric_info.get("base_table"),
        "default_agg": metric_info.get("default_agg"),
        "description": metric_info.get("description", ""),
    }


def _context_candidate(context_name: str) -> dict:
    context_info = SEMANTIC_CONTEXTS.get(context_name, {})
    return {
        "context_name": context_name,
        "score": 0.0,
        "lexical_score": 0.0,
        "embedding_score": 0.0,
        "status": context_info.get("status"),
        "table": context_info.get("table"),
        "matched_alias": None,
    }


def find_baseline_metric_candidates(question: str, top_k: int = 5) -> list:
    """
    Retrieval de métricas com pesos fixos.
    Sem support_query, sem classifier_priority, sem pesos dinâmicos.
    """
    lexical_candidates = find_metric_candidates(question, top_k=top_k)
    embedding_candidates = embedding_engine.match_metric(question, top_k=top_k)

    merged = {}
    for candidate in lexical_candidates:
        metric_name = candidate["metric_name"]
        item = _metric_candidate(metric_name)
        item.update(candidate)
        item["lexical_score"] = float(candidate.get("score", 0.0))
        merged[metric_name] = item

    for candidate in embedding_candidates:
        metric_name = candidate["metric"]
        if metric_name not in merged:
            merged[metric_name] = _metric_candidate(metric_name)
        merged[metric_name]["embedding_score"] = max(
            merged[metric_name].get("embedding_score", 0.0),
            float(candidate.get("score", 0.0)),
        )

    results = []
    for _, item in merged.items():
        item["score"] = round(
            W_METRIC_LEXICAL * item.get("lexical_score", 0.0)
            + W_METRIC_EMBEDDING * item.get("embedding_score", 0.0),
            4,
        )
        results.append(item)

    results.sort(key=lambda x: (x["score"], x.get("lexical_score", 0.0), x.get("embedding_score", 0.0)), reverse=True)
    return results[:top_k]


def find_baseline_context_candidates(question: str, top_k: int = 5) -> list:
    """
    Cenário 1 básico:
    - Contextos apenas por evidência lexical explícita.
    - Sem embedding de contexto.
    - Sem context_priority.
    - Sem C3.
    """
    lexical_candidates = find_context_candidates(question)

    results = []
    for candidate in lexical_candidates:
        context_name = candidate["context_name"]
        item = _context_candidate(context_name)
        item.update(candidate)
        item["lexical_score"] = float(candidate.get("score", 0.0))
        item["embedding_score"] = 0.0
        item["score"] = item["lexical_score"]
        results.append(item)

    results.sort(
        key=lambda x: (
            x.get("score", 0.0),
            x.get("lexical_score", 0.0),
        ),
        reverse=True,
    )

    return results[:top_k]

def _select_contexts(question: str, selected_metric: str | None, context_candidates: list) -> list[str]:
    if not selected_metric:
        return []

    metric_info = SEMANTIC_METRICS.get(selected_metric, {})
    base_table = metric_info.get("base_table")

    selected_contexts = []

    for candidate in context_candidates:
        context_name = candidate.get("context_name")

        if not context_name:
            continue

        # Só aceita contexto se houver evidência lexical explícita
        has_explicit_evidence = (
            candidate.get("lexical_score", 0.0) > 0
            or bool(candidate.get("matched_alias"))
        )

        if not has_explicit_evidence:
            continue

        # Validação estrutural: só aceita se existir join entre tabela base e contexto
        join_sql = BASE_TABLE_CONTEXT_JOINS.get(base_table, {}).get(context_name)
        if not join_sql:
            continue

        selected_contexts.append(context_name)

    return list(dict.fromkeys(selected_contexts))

def build_baseline_package(G, question: str):
    retriever_logger.info("Retrieval C1 (base) para: %r", question)

    normalized = normalizer.normalize(question)
    retrieval_query = normalized.get("base") or question
    analytical_intent = normalized.get("analytical_intent", {})

    retriever_logger.info("Pergunta normalizada: %r", retrieval_query)

    metric_candidates = find_baseline_metric_candidates(retrieval_query, top_k=5)
    context_candidates = find_baseline_context_candidates(retrieval_query, top_k=5)

    selected_metric = metric_candidates[0]["metric_name"] if metric_candidates else None
    selected_contexts = _select_contexts(question, selected_metric, context_candidates)

    retriever_logger.info("Métrica: %s | Contextos: %s", selected_metric, selected_contexts)

    signal_subgraph = None
    warnings = []
    if selected_metric:
        signal_subgraph = build_subgraph_from_signals(
            metric_name=selected_metric,
            contexts=selected_contexts,
            question=question,
            prefer_trip_time="start",
        )
        warnings = signal_subgraph.get("warnings", [])
    else:
        warnings = ["Não foi possível inferir uma métrica principal."]

    retrieval_security_score = compute_retrieval_security_score(signal_subgraph)

    return {
        "question": question,
        "normalized_question": normalized,
        "retrieval_query": retrieval_query,
        "selected_requirement": None,
        "selected_metric": selected_metric,
        "selected_contexts": signal_subgraph.get("valid_contexts", selected_contexts) if signal_subgraph else selected_contexts,
        "analytical_intent": analytical_intent,
        "signal_subgraph": signal_subgraph,
        "signal_warnings": warnings,
        "metric_candidates": metric_candidates,
        "context_candidates": context_candidates,
        "requirement_candidates": [],
        "requirement_graph_package": None,
        "retrieval_security_score": retrieval_security_score,
    }