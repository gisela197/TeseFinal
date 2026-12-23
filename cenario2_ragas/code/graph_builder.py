import json
import os
from typing import Any, Dict, Optional

import networkx as nx
import semantic_model as sm


DEFAULT_GRAPH_PATH = os.path.join(os.path.dirname(__file__), "data", "graph.json")


def _ensure_semantic_model_initialised(db_metadata: Optional[Dict[str, Any]], schema: str) -> None:
    """Inicializa o modelo semântico com metadados reais quando disponíveis.

    Mantém compatibilidade com versões antigas do semantic_model.py: se a função
    de inicialização não existir, o grafo é criado com o que já estiver carregado.
    """
    initialise = getattr(sm, "initialise_semantic_model_from_metadata", None)
    if callable(initialise):
        initialise(db_metadata or {}, schema=schema)


def _add_classifier_edges(G: nx.DiGraph, source_node: str, classifiers: list[str]) -> None:
    for classifier in classifiers or []:
        classifier_node = f"classifier:{classifier}"
        if classifier_node not in G:
            G.add_node(
                classifier_node,
                id=classifier_node,
                name=classifier,
                node_type="classifier",
                classifier=classifier,
                description=f"Classificador analítico {classifier}",
            )
        G.add_edge(source_node, classifier_node, relation="has_classifier")


def _node_priority(attrs: Dict[str, Any]) -> float:
    try:
        return float(attrs.get("classifier_priority", attrs.get("priority_score", 0.0)) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def build_graph(db_metadata: Optional[Dict[str, Any]] = None, schema: str = "analytics") -> nx.DiGraph:
    """Constrói o grafo semântico principal do domínio.

    O grafo principal aproxima o cenário da abordagem do artigo: os
    classificadores C1/C2/C3 são propriedades dos nós e também nós explícitos,
    permitindo que o retriever avalie caminhos completos, não apenas métricas
    isoladas.
    """
    _ensure_semantic_model_initialised(db_metadata=db_metadata, schema=schema)

    G = nx.DiGraph()

    # 1. Objetos físicos do DW: vindos da BD quando há metadados.
    for obj_name, attrs in getattr(sm, "DW_OBJECTS", {}).items():
        classifiers = list(attrs.get("classifiers", []))
        G.add_node(
            obj_name,
            id=obj_name,
            name=obj_name,
            node_type="dw_object",
            schema=attrs.get("schema", schema),
            object_type=attrs.get("type"),
            layer=attrs.get("layer"),
            status=attrs.get("status", "available"),
            description=attrs.get("description", ""),
            columns=attrs.get("columns", []),
            classifiers=classifiers,
            classifier_priority=_node_priority(attrs),
            classifier_explanations=attrs.get("classifier_explanations", []),
        )
        _add_classifier_edges(G, obj_name, classifiers)

    # 2. Métricas semânticas.
    for metric_name, metric_info in getattr(sm, "SEMANTIC_METRICS", {}).items():
        classifiers = list(metric_info.get("classifiers", []))
        G.add_node(
            metric_name,
            id=metric_name,
            name=metric_name,
            node_type="metric",
            description=metric_info.get("description", ""),
            aliases=metric_info.get("aliases", []),
            base_table=metric_info.get("base_table"),
            metric_type=metric_info.get("metric_type"),
            value_field_sql=metric_info.get("value_field_sql"),
            expression_sql=metric_info.get("expression_sql"),
            metric_filter_sql=metric_info.get("metric_filter_sql"),
            required_tables=metric_info.get("required_tables", []),
            allowed_contexts=metric_info.get("allowed_contexts", []),
            default_agg=metric_info.get("default_agg"),
            allowed_aggs=metric_info.get("allowed_aggs", []),
            classifiers=classifiers,
            classifier_priority=_node_priority(metric_info),
            classifier_explanations=metric_info.get("classifier_explanations", []),
        )
        _add_classifier_edges(G, metric_name, classifiers)

    # 3. Contextos semânticos.
    for ctx_name, ctx_info in getattr(sm, "SEMANTIC_CONTEXTS", {}).items():
        classifiers = list(ctx_info.get("classifiers", []))
        G.add_node(
            ctx_name,
            id=ctx_name,
            name=ctx_name,
            node_type="context",
            description=ctx_info.get("description", ""),
            aliases=ctx_info.get("aliases", []),
            table=ctx_info.get("table"),
            group_fields=ctx_info.get("group_fields", {}),
            fact_group_fields=ctx_info.get("fact_group_fields", {}),
            status=ctx_info.get("status", "available"),
            classifiers=classifiers,
            classifier_priority=_node_priority(ctx_info),
            classifier_explanations=ctx_info.get("classifier_explanations", []),
        )
        _add_classifier_edges(G, ctx_name, classifiers)

    # 4. Relações métrica -> tabela/contexto.
    for metric_name, metric_info in getattr(sm, "SEMANTIC_METRICS", {}).items():
        base_table = metric_info.get("base_table")
        if base_table:
            G.add_edge(metric_name, base_table, relation="uses_base_table")
        for table_name in metric_info.get("required_tables", []):
            G.add_edge(metric_name, table_name, relation="requires_table")
        for ctx_name in metric_info.get("allowed_contexts", []):
            G.add_edge(metric_name, ctx_name, relation="allows_context")

    # 5. Relações contexto -> dimensão física.
    for ctx_name, ctx_info in getattr(sm, "SEMANTIC_CONTEXTS", {}).items():
        table_name = ctx_info.get("table")
        if table_name:
            G.add_edge(ctx_name, table_name, relation="uses_dimension")

    # 6. Relações físicas/semânticas de join.
    for base_table, ctx_map in getattr(sm, "BASE_TABLE_CONTEXT_JOINS", {}).items():
        for ctx_name, join_sql in (ctx_map or {}).items():
            if not join_sql:
                continue
            if ctx_name == "__metric_dimension__":
                target_table = "dim_metric"
                semantic_role = "metric_dimension"
            else:
                ctx_info = getattr(sm, "SEMANTIC_CONTEXTS", {}).get(ctx_name, {})
                target_table = ctx_info.get("table")
                semantic_role = ctx_name
            if target_table:
                G.add_edge(
                    base_table,
                    target_table,
                    relation="joinable_to",
                    semantic_role=semantic_role,
                    join_sql=join_sql,
                )

    return G


def save_graph(graph: nx.DiGraph, path: Optional[str] = None) -> str:
    if path is None:
        path = DEFAULT_GRAPH_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = nx.node_link_data(graph)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    return path


def _print_graph_summary(graph: nx.DiGraph, saved_path: Optional[str] = None) -> None:
    print("\n" + "=" * 80)
    print("GRAFO CRIADO!")
    print("=" * 80)
    print(f"Número de nós: {graph.number_of_nodes()}")
    print(f"Número de relações: {graph.number_of_edges()}")

    node_types: Dict[str, int] = {}
    for _, attrs in graph.nodes(data=True):
        node_type = attrs.get("node_type", "unknown")
        node_types[node_type] = node_types.get(node_type, 0) + 1

    print("\nDistribuição dos nós:")
    for node_type, count in sorted(node_types.items()):
        print(f"  - {node_type}: {count}")

    if saved_path:
        print(f"\nGrafo guardado em: {saved_path}")
    print("Grafo pronto para utilização.")


if __name__ == "__main__":
    try:
        from db_executor import DBExecutor

        db = DBExecutor()
        graph = build_graph(db_metadata=db.get_metadata(), schema=db.schema)
    except Exception as exc:
        print(f"Aviso: não foi possível carregar metadados da BD ({exc}). A criar grafo com configuração local.")
        graph = build_graph()

    saved = save_graph(graph)
    _print_graph_summary(graph, saved_path=saved)
