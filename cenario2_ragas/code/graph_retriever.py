import json
import os
from typing import Any, Dict, Iterable, Optional

import networkx as nx

from embedding_engine import embedding_engine
from graph_builder import build_graph
import semantic_model as sm

GRAPH_PATH = os.environ.get(
    "CENARIO2_GRAPH_PATH",
    os.path.join(os.path.dirname(__file__), "data", "graph.json"),
)


def load_graph(db_metadata: Optional[Dict[str, Any]] = None, schema: str = "analytics") -> nx.DiGraph:
    """Carrega/constrói o grafo principal classificado."""
    if db_metadata is not None:
        return build_graph(db_metadata=db_metadata, schema=schema)

    if os.path.exists(GRAPH_PATH):
        with open(GRAPH_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return nx.node_link_graph(data)

    return build_graph()


def _clamp_score(score: Any) -> float:
    if score is None:
        return 0.0
    try:
        value = float(score)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(value, 1.0))


def _get_retrieval_mode() -> str:
    fn = getattr(sm, "get_retrieval_mode", None)
    if callable(fn):
        return fn()
    policy = getattr(sm, "_CLASSIFIER_POLICY", {})
    return str(policy.get("retrieval_mode", "embedding_only"))


def _get_dynamic_embedding_weights(embedding_score: float) -> tuple[float, float, float]:
    fn = getattr(sm, "get_dynamic_embedding_weights", None)
    if callable(fn):
        return fn(embedding_score)
    return 0.0, 0.70, 0.30


def _policy_section(name: str, default: dict) -> dict:
    policy = getattr(sm, "_CLASSIFIER_POLICY", {}) or {}
    section = policy.get(name, default)
    return section if isinstance(section, dict) else default


def _graph_path_component_weights() -> dict:
    return _policy_section("graph_path_components", {
        "metric_priority": 0.25,
        "context_priority": 0.20,
        "table_priority": 0.25,
        "structural_integrity": 0.15,
        "join_coverage": 0.10,
        "allowed_context_coverage": 0.05,
    })


def _graph_path_scoring_weights() -> dict:
    return _policy_section("graph_path_scoring", {
        "retrieval_score": 0.70,
        "graph_path_score": 0.30,
    })


def _node_priority(G: nx.DiGraph, node: Optional[str]) -> float:
    if not node or node not in G:
        return 0.0
    attrs = G.nodes[node]
    return _clamp_score(attrs.get("classifier_priority", attrs.get("priority_score", 0.0)))


def _node_classifiers(G: nx.DiGraph, node: Optional[str]) -> list[str]:
    if not node or node not in G:
        return []
    return list(G.nodes[node].get("classifiers", []) or [])


def _edge_exists(G: nx.DiGraph, source: Optional[str], target: Optional[str], relation: Optional[str] = None) -> bool:
    if not source or not target or source not in G or target not in G:
        return False
    if not G.has_edge(source, target):
        return False
    if relation is None:
        return True
    edge_relation = G.edges[source, target].get("relation") or G.edges[source, target].get("edge_type")
    return edge_relation == relation


def _metric_candidate_from_model(metric_name: str) -> dict:
    metric_info = sm.SEMANTIC_METRICS.get(metric_name, {})
    return {
        "metric_name": metric_name,
        "score": 0.0,
        "lexical_score": 0.0,
        "embedding_score": 0.0,
        "hybrid_score": 0.0,
        "retrieval_score": 0.0,
        "graph_path_score": 0.0,
        "base_table": metric_info.get("base_table"),
        "default_agg": metric_info.get("default_agg"),
        "description": metric_info.get("description", ""),
        "classifiers": sm.get_metric_classifiers(metric_name),
        "classifier_priority": sm.metric_classifier_priority(metric_name),
        "has_analytical_classifiers": sm.has_analytical_classifiers(metric_name),
    }


def _context_candidate_from_model(context_name: str) -> dict:
    ctx_info = sm.SEMANTIC_CONTEXTS.get(context_name, {})
    return {
        "context_name": context_name,
        "score": 0.0,
        "lexical_score": 0.0,
        "embedding_score": 0.0,
        "hybrid_score": 0.0,
        "retrieval_score": 0.0,
        "graph_path_score": 0.0,
        "status": ctx_info.get("status"),
        "table": ctx_info.get("table"),
        "matched_alias": None,
        "classifiers": sm.get_context_classifiers(context_name),
        "classifier_priority": sm.context_classifier_priority(context_name),
    }


def _effective_classifier_priority(raw_priority: float, lexical_score: float, embedding_score: float) -> float:
    semantic_evidence = max(_clamp_score(lexical_score), _clamp_score(embedding_score))
    evidence_gate = max(0.40, semantic_evidence)
    return round(_clamp_score(raw_priority) * evidence_gate, 4)


def _average(values: Iterable[float]) -> float:
    clean = [_clamp_score(v) for v in values]
    if not clean:
        return 0.0
    return round(sum(clean) / len(clean), 4)


def _candidate_graph_path_score(G: nx.DiGraph, metric_name: str, contexts: list[str]) -> tuple[float, dict]:
    metric = sm.SEMANTIC_METRICS.get(metric_name, {})
    base_table = metric.get("base_table")
    required_tables = list(dict.fromkeys(metric.get("required_tables", []) or []))
    contexts = list(dict.fromkeys(contexts or []))

    metric_priority = _node_priority(G, metric_name)
    context_priorities = [_node_priority(G, ctx) for ctx in contexts]

    table_nodes = list(dict.fromkeys([base_table] + required_tables + [sm.SEMANTIC_CONTEXTS.get(c, {}).get("table") for c in contexts]))
    table_nodes = [t for t in table_nodes if t]
    table_priorities = [_node_priority(G, t) for t in table_nodes]

    structural_checks = []
    if metric_name in G and base_table:
        structural_checks.append(1.0 if (_edge_exists(G, metric_name, base_table, "uses_base_table") or _edge_exists(G, metric_name, base_table, "stored_in")) else 0.0)

    for table in required_tables:
        structural_checks.append(1.0 if _edge_exists(G, metric_name, table, "requires_table") else 0.0)

    join_checks = []
    allowed_context_checks = []
    for ctx in contexts:
        ctx_table = sm.SEMANTIC_CONTEXTS.get(ctx, {}).get("table")
        allowed_context_checks.append(1.0 if _edge_exists(G, metric_name, ctx, "allows_context") else 0.0)
        if base_table and ctx_table:
            join_checks.append(1.0 if _edge_exists(G, base_table, ctx_table, "joinable_to") else 0.0)
            structural_checks.append(1.0 if _edge_exists(G, ctx, ctx_table, "uses_dimension") else 0.0)

    metric_component = metric_priority
    context_component = _average(context_priorities)
    table_component = _average(table_priorities)
    structural_component = _average(structural_checks)
    join_component = _average(join_checks) if join_checks else 1.0
    allowed_context_component = _average(allowed_context_checks) if allowed_context_checks else 1.0

    weights = _graph_path_component_weights()
    graph_path_score = (
        float(weights.get("metric_priority", 0.25)) * metric_component
        + float(weights.get("context_priority", 0.20)) * context_component
        + float(weights.get("table_priority", 0.25)) * table_component
        + float(weights.get("structural_integrity", 0.15)) * structural_component
        + float(weights.get("join_coverage", 0.10)) * join_component
        + float(weights.get("allowed_context_coverage", 0.05)) * allowed_context_component
    )

    path_nodes = list(dict.fromkeys([metric_name] + table_nodes + contexts))
    explanation = {
        "metric_priority": round(metric_component, 4),
        "context_priority_avg": round(context_component, 4),
        "table_priority_avg": round(table_component, 4),
        "structural_integrity": round(structural_component, 4),
        "join_coverage": round(join_component, 4),
        "allowed_context_coverage": round(allowed_context_component, 4),
        "path_nodes": path_nodes,
        "path_classifiers": {node: _node_classifiers(G, node) for node in path_nodes if node in G},
    }
    return round(min(graph_path_score, 1.0), 4), explanation


def _strong_explicit_metric_filter(question: str, top_k: int = 10) -> tuple[set[str], Dict[str, float], bool]:
    """Filtro genérico por aliases fortes, sem hard code de métricas."""
    lexical_candidates = sm.find_metric_candidates(question, top_k=top_k)
    lexical_scores = {c["metric_name"]: _clamp_score(c.get("score", 0.0)) for c in lexical_candidates}
    if not lexical_scores:
        return set(), lexical_scores, False
    max_lexical = max(lexical_scores.values())
    if max_lexical < 0.95:
        return set(), lexical_scores, False
    allowed = {m for m, s in lexical_scores.items() if s >= max(0.95, max_lexical - 0.03)}
    return allowed, lexical_scores, bool(allowed)


def _strong_explicit_context_filter(question: str) -> tuple[set[str], Dict[str, float], Dict[str, str], bool]:
    lexical_candidates = sm.find_context_candidates(question)
    lexical_scores: Dict[str, float] = {}
    matched_aliases: Dict[str, str] = {}
    for c in lexical_candidates:
        ctx = c["context_name"]
        lexical_scores[ctx] = max(lexical_scores.get(ctx, 0.0), _clamp_score(c.get("score", 0.0)))
        if c.get("matched_alias"):
            matched_aliases[ctx] = c.get("matched_alias")
    if not lexical_scores:
        return set(), lexical_scores, matched_aliases, False
    max_lexical = max(lexical_scores.values())
    if max_lexical < 0.90:
        return set(), lexical_scores, matched_aliases, False
    allowed = {ctx for ctx, s in lexical_scores.items() if s >= max(0.90, max_lexical - 0.05)}
    return allowed, lexical_scores, matched_aliases, bool(allowed)



def _has_explicit_context_signal(candidate: dict) -> bool:
    """Devolve True quando o contexto tem evidência textual forte na pergunta.

    Importante: C3/context_priority reforça um contexto já identificado,
    mas não deve criar contextos novos sozinho.
    """
    return (
        _clamp_score(candidate.get("lexical_score", 0.0)) >= 0.75
        or candidate.get("matched_alias") is not None
        or bool(candidate.get("explicit_alias_match", False))
    )


def _question_requires_time_context(question: str) -> bool:
    """O contexto temporal entra sem alias explícito só quando há filtro/agrupamento temporal."""
    infer_time_filter = getattr(sm, "infer_time_filter", None)
    infer_time_grouping = getattr(sm, "infer_time_grouping", None)

    time_filter = infer_time_filter(question) if callable(infer_time_filter) else None
    time_grouping = infer_time_grouping(question) if callable(infer_time_grouping) else None

    return bool(time_filter or time_grouping)


def _choose_contexts_for_metric(metric_name: str, context_candidates: list, question: str) -> list[str]:
    """Seleciona contextos sem hard code linguístico.

    Regras:
    1. O contexto tem de estar permitido pela métrica.
    2. Um contexto só entra se tiver evidência textual explícita/lexical na pergunta.
    3. O contexto time também pode entrar quando existir filtro ou agrupamento temporal inferido.
    4. C3/classifier_priority apenas reforça contextos já identificados; não cria contextos sozinho.

    Nota: perguntas como "Quem fez mais viagens?" ficam sem contexto se não houver
    alias explícito de entidade. Isto é intencional para evitar hard code do tipo
    "quem -> bus". Para essas perguntas, a pergunta deve ser reformulada com
    contexto explícito, por exemplo "Que autocarro fez mais viagens?".
    """
    allowed_contexts = set(sm.get_available_contexts_for_metric(metric_name))
    selected: list[str] = []

    for cand in context_candidates:
        ctx = cand.get("context_name")
        if ctx not in allowed_contexts:
            continue

        if _has_explicit_context_signal(cand):
            selected.append(ctx)

    if "time" in allowed_contexts and _question_requires_time_context(question):
        selected.append("time")

    return list(dict.fromkeys(selected))

def find_hybrid_metric_candidates(G: nx.DiGraph, question: str, top_k: int = 5) -> list:
    retrieval_mode = _get_retrieval_mode()
    embedding_candidates = embedding_engine.match_metric(question, top_k=max(top_k, 10))
    dimensional_intent = sm.has_dimensional_intent(question)
    explicit_allowed, lexical_scores, explicit_filter_applied = _strong_explicit_metric_filter(question, top_k=max(top_k, 10))

    merged: Dict[str, Dict[str, Any]] = {}
    for cand in embedding_candidates:
        metric_name = cand.get("metric")
        if not metric_name:
            continue
        if explicit_filter_applied and metric_name not in explicit_allowed:
            continue
        if metric_name not in merged:
            merged[metric_name] = _metric_candidate_from_model(metric_name)
        merged[metric_name]["embedding_score"] = max(
            merged[metric_name].get("embedding_score", 0.0),
            _clamp_score(cand.get("embedding_score", cand.get("score", 0.0))),
        )

    if explicit_filter_applied:
        for metric_name in explicit_allowed:
            if metric_name not in merged:
                merged[metric_name] = _metric_candidate_from_model(metric_name)

    final_candidates = []
    for metric_name, item in merged.items():
        lexical_score = _clamp_score(lexical_scores.get(metric_name, 0.0))
        embedding_score = _clamp_score(item.get("embedding_score", 0.0))
        raw_classifier_priority = _clamp_score(item.get("classifier_priority", 0.0))
        effective_classifier_priority = _effective_classifier_priority(raw_classifier_priority, lexical_score, embedding_score)

        if retrieval_mode == "embedding_only":
            w_lex, w_emb, w_pri = _get_dynamic_embedding_weights(embedding_score)
        else:
            w_lex, w_emb, w_pri = sm.get_dynamic_metric_weights(lexical_score)

        c3_bonus = sm.get_c3_dimensional_intent_bonus() if dimensional_intent and "C3" in item.get("classifiers", []) else 0.0
        retrieval_score = (w_lex * lexical_score) + (w_emb * embedding_score) + (w_pri * effective_classifier_priority) + c3_bonus

        item["lexical_score"] = lexical_score
        item["retrieval_score"] = round(min(retrieval_score, 1.0), 4)
        item["hybrid_score"] = item["retrieval_score"]
        item["score"] = item["hybrid_score"]
        item["effective_classifier_priority"] = effective_classifier_priority
        item["dimensional_intent"] = dimensional_intent
        item["classifier_weights"] = {
            "w_lexical": w_lex,
            "w_embedding": w_emb,
            "w_classifier_priority": w_pri,
            "raw_classifier_priority": raw_classifier_priority,
            "effective_classifier_priority": effective_classifier_priority,
            "c3_bonus_applied": c3_bonus > 0,
            "path_score_applied": False,
            "explicit_alias_filter_applied": explicit_filter_applied,
            "ambiguity_tiebreaker_applied": False,
        }
        final_candidates.append(item)

    final_candidates.sort(
        key=lambda x: (
            x.get("hybrid_score", 0.0),
            x.get("lexical_score", 0.0),
            x.get("effective_classifier_priority", 0.0),
            x.get("embedding_score", 0.0),
        ),
        reverse=True,
    )
    return final_candidates[:top_k]


def find_hybrid_context_candidates(G: nx.DiGraph, question: str, top_k: int = 5) -> list:
    embedding_candidates = embedding_engine.match_context(question, top_k=max(top_k, 10))
    dimensional_intent = sm.has_dimensional_intent(question)
    explicit_allowed, lexical_scores, matched_aliases, explicit_filter_applied = _strong_explicit_context_filter(question)

    merged: Dict[str, Dict[str, Any]] = {}
    for cand in embedding_candidates:
        context_name = cand.get("context")
        if not context_name:
            continue
        if explicit_filter_applied and context_name not in explicit_allowed:
            continue
        if context_name not in merged:
            merged[context_name] = _context_candidate_from_model(context_name)
        merged[context_name]["embedding_score"] = max(
            merged[context_name].get("embedding_score", 0.0),
            _clamp_score(cand.get("embedding_score", cand.get("score", 0.0))),
        )

    if explicit_filter_applied:
        for context_name in explicit_allowed:
            if context_name not in merged:
                merged[context_name] = _context_candidate_from_model(context_name)
            merged[context_name]["matched_alias"] = matched_aliases.get(context_name)

    min_embedding, min_priority = sm.get_context_filter_thresholds()
    w_lex, w_emb, w_ctx = sm.get_context_score_weights()
    final_candidates = []

    for context_name, item in merged.items():
        lexical_score = _clamp_score(lexical_scores.get(context_name, 0.0))
        embedding_score = _clamp_score(item.get("embedding_score", 0.0))
        context_priority = _node_priority(G, context_name) or _clamp_score(item.get("classifier_priority", sm.context_classifier_priority(context_name)))
        c3_bonus = sm.get_c3_dimensional_intent_bonus() if dimensional_intent and "C3" in item.get("classifiers", []) else 0.0

        if not explicit_filter_applied:
            if lexical_score == 0 and embedding_score < min_embedding and context_priority < min_priority:
                continue

        graph_path_score = context_priority
        hybrid_score = (w_lex * lexical_score) + (w_emb * embedding_score) + (w_ctx * graph_path_score) + c3_bonus
        item["lexical_score"] = lexical_score
        item["graph_path_score"] = round(graph_path_score, 4)
        item["hybrid_score"] = round(min(hybrid_score, 1.0), 4)
        item["score"] = item["hybrid_score"]
        item["dimensional_intent"] = dimensional_intent
        item["matched_alias"] = item.get("matched_alias") or matched_aliases.get(context_name)
        item["classifier_weights"] = {
            "w_lexical": w_lex,
            "w_embedding": w_emb,
            "w_context_path_priority": w_ctx,
            "c3_bonus_applied": c3_bonus > 0,
            "explicit_alias_filter_applied": explicit_filter_applied,
        }
        final_candidates.append(item)

    final_candidates.sort(
        key=lambda x: (
            x.get("hybrid_score", 0.0),
            x.get("lexical_score", 0.0),
            x.get("graph_path_score", 0.0),
            x.get("embedding_score", 0.0),
        ),
        reverse=True,
    )
    return final_candidates[:top_k]


def _build_metric_scenarios(G: nx.DiGraph, question: str, metric_candidates: list, context_candidates: list) -> list:
    scenarios = []
    for candidate in metric_candidates:
        metric_name = candidate["metric_name"]
        selected_contexts = _choose_contexts_for_metric(metric_name, context_candidates, question)
        graph_path_score, graph_path_details = _candidate_graph_path_score(G, metric_name, selected_contexts)

        candidate = dict(candidate)
        retrieval_score = _clamp_score(candidate.get("retrieval_score", candidate.get("score", 0.0)))
        scoring_weights = _graph_path_scoring_weights()
        w_retrieval = float(scoring_weights.get("retrieval_score", 0.70))
        w_path = float(scoring_weights.get("graph_path_score", 0.30))
        total_weight = max(w_retrieval + w_path, 1e-9)
        scenario_score = ((w_retrieval * retrieval_score) + (w_path * graph_path_score)) / total_weight

        candidate["graph_path_score"] = graph_path_score
        candidate["graph_path_details"] = graph_path_details
        candidate["score"] = round(min(scenario_score, 1.0), 4)
        candidate["hybrid_score"] = candidate["score"]
        candidate.setdefault("classifier_weights", {})["path_score_applied"] = True
        candidate["classifier_weights"]["w_retrieval_score"] = round(w_retrieval / total_weight, 4)
        candidate["classifier_weights"]["w_graph_path_score"] = round(w_path / total_weight, 4)

        signal_subgraph = sm.build_subgraph_from_signals(
            metric_name=metric_name,
            contexts=selected_contexts,
            question=question,
            prefer_trip_time="start",
        )
        signal_subgraph["graph_path_score"] = graph_path_score
        signal_subgraph["graph_path_details"] = graph_path_details

        scenarios.append({
            "metric_name": metric_name,
            "candidate": candidate,
            "selected_contexts": selected_contexts,
            "signal_subgraph": signal_subgraph,
            "priority_nodes": signal_subgraph.get("priority_nodes", []),
            "warnings": signal_subgraph.get("warnings", []),
            "graph_path_score": graph_path_score,
            "graph_path_details": graph_path_details,
        })

    scenarios.sort(
        key=lambda s: (
            s["candidate"].get("score", 0.0),
            s["candidate"].get("lexical_score", 0.0),
            s["candidate"].get("effective_classifier_priority", 0.0),
            s["candidate"].get("embedding_score", 0.0),
        ),
        reverse=True,
    )
    return scenarios


def build_semantic_graph_package(G: nx.DiGraph, question: str):
    metric_candidates = find_hybrid_metric_candidates(G, question, top_k=5)
    context_candidates = find_hybrid_context_candidates(G, question, top_k=5)
    metric_scenarios = _build_metric_scenarios(G, question, metric_candidates, context_candidates)

    primary_scenario = metric_scenarios[0] if metric_scenarios else None
    best_metric_candidate = primary_scenario.get("candidate") if primary_scenario else None
    selected_metric = best_metric_candidate["metric_name"] if best_metric_candidate else None
    selected_contexts = primary_scenario.get("selected_contexts", []) if primary_scenario else []
    signal_subgraph = primary_scenario.get("signal_subgraph") if primary_scenario else None
    priority_nodes = signal_subgraph.get("priority_nodes", []) if signal_subgraph else []

    if not selected_metric:
        return {
            "question": question,
            "selected_metric": None,
            "selected_contexts": [],
            "metric_candidates": metric_candidates,
            "context_candidates": context_candidates,
            "metric_scenarios": metric_scenarios,
            "best_metric_candidate": None,
            "signal_subgraph": None,
            "priority_nodes": [],
            "signal_warnings": ["Não foi possível inferir uma métrica principal."],
        }

    return {
        "question": question,
        "selected_metric": selected_metric,
        "selected_contexts": selected_contexts,
        "metric_candidates": [s["candidate"] for s in metric_scenarios],
        "context_candidates": context_candidates,
        "metric_scenarios": metric_scenarios,
        "best_metric_candidate": best_metric_candidate,
        "signal_subgraph": signal_subgraph,
        "priority_nodes": priority_nodes,
        "signal_warnings": signal_subgraph.get("warnings", []) if signal_subgraph else [],
    }
