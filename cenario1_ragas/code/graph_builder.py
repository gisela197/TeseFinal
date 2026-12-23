import json
import os
import networkx as nx

from semantic_model import DW_OBJECTS, SEMANTIC_METRICS, SEMANTIC_CONTEXTS, BASE_TABLE_CONTEXT_JOINS


def build_graph():
    G = nx.DiGraph()

    for obj_name, attrs in DW_OBJECTS.items():
        G.add_node(
            obj_name,
            id=obj_name,
            name=obj_name,
            node_type="dw_object",
            object_type=attrs.get("type"),
            schema=attrs.get("schema", "analytics"),
            layer=attrs.get("layer"),
            status=attrs.get("status", "available"),
            description=attrs.get("description", ""),
        )

    for metric_name, metric_info in SEMANTIC_METRICS.items():
        G.add_node(
            metric_name,
            id=metric_name,
            name=metric_name,
            node_type="metric",
            metric_type=metric_info.get("metric_type"),
            description=metric_info.get("description", ""),
            aliases=metric_info.get("aliases", []),
            base_table=metric_info.get("base_table"),
            expression_sql=metric_info.get("expression_sql"),
            metric_filter_sql=metric_info.get("metric_filter_sql"),
            required_tables=metric_info.get("required_tables", []),
            allowed_contexts=metric_info.get("allowed_contexts", []),
            default_agg=metric_info.get("default_agg"),
        )

    for ctx_name, ctx_info in SEMANTIC_CONTEXTS.items():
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
        )

    for metric_name, metric_info in SEMANTIC_METRICS.items():
        base_table = metric_info.get("base_table")
        if base_table and base_table in G:
            G.add_edge(metric_name, base_table, relation="stored_in")

        for table_name in metric_info.get("required_tables", []):
            if table_name in G:
                G.add_edge(metric_name, table_name, relation="requires_table")

        for ctx_name in metric_info.get("allowed_contexts", []):
            if ctx_name in G:
                G.add_edge(metric_name, ctx_name, relation="allows_context")

    for ctx_name, ctx_info in SEMANTIC_CONTEXTS.items():
        table_name = ctx_info.get("table")
        if table_name and table_name in G:
            G.add_edge(ctx_name, table_name, relation="mapped_to")

    for base_table, ctx_map in BASE_TABLE_CONTEXT_JOINS.items():
        for ctx_name, join_sql in ctx_map.items():
            if not join_sql:
                continue
            if ctx_name == "__metric_dimension__":
                continue
            if base_table in G and ctx_name in SEMANTIC_CONTEXTS:
                ctx_table = SEMANTIC_CONTEXTS[ctx_name].get("table")
                if ctx_table and ctx_table in G:
                    G.add_edge(
                        base_table,
                        ctx_table,
                        relation="joinable_to",
                        join_sql=join_sql,
                        semantic_role=ctx_name,
                    )

    return G


DEFAULT_GRAPH_PATH = os.path.join(os.path.dirname(__file__), "data", "graph.json")

def save_graph(graph, path=DEFAULT_GRAPH_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = nx.node_link_data(graph)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    graph = build_graph()
    save_graph(graph)
    print("Grafo base criado com sucesso!")
    print("Número de nós:", graph.number_of_nodes())
    print("Número de relações:", graph.number_of_edges())
