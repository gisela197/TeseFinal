import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = "".join(
        c for c in unicodedata.normalize("NFD", text)
        if unicodedata.category(c) != "Mn"
    )
    text = re.sub(r"[^\w\s/%-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def score_alias_match(question_norm: str, aliases: List[str]) -> float:
    """Match lexical simples. Não há expansão semântica nem classificação."""
    if not aliases:
        return 0.0

    best_score = 0.0
    question_tokens = set(question_norm.split())

    for alias in aliases:
        alias_norm = normalize_text(alias)
        if not alias_norm:
            continue

        if alias_norm == question_norm:
            best_score = max(best_score, 1.0)
            continue

        if alias_norm in question_norm:
            best_score = max(best_score, 0.9)
            continue

        alias_tokens = set(alias_norm.split())
        if alias_tokens:
            overlap = len(alias_tokens & question_tokens) / len(alias_tokens)
            best_score = max(best_score, round(overlap * 0.7, 3))

    return round(best_score, 3)


# ---------------------------------------------------------------------------
# Helpers temporais mínimos
# ---------------------------------------------------------------------------

def infer_time_filter(question: str) -> Optional[Dict[str, Any]]:
    q = normalize_text(question)
    month_map = {
        "janeiro": 1,
        "fevereiro": 2,
        "marco": 3,
        "abril": 4,
        "maio": 5,
        "junho": 6,
        "julho": 7,
        "agosto": 8,
        "setembro": 9,
        "outubro": 10,
        "novembro": 11,
        "dezembro": 12,
    }

    for month_name, month_num in month_map.items():
        if f" {month_name} " in f" {q} " or f"mes de {month_name}" in q:
            year_match = re.search(r"\b(19\d{2}|20\d{2}|21\d{2})\b", q)
            return {
                "type": "named_month",
                "month": month_num,
                "month_name": month_name,
                "year": int(year_match.group(1)) if year_match else None,
            }

    return None


def time_filter_to_sql(time_filter: Dict[str, Any], time_field_sql: str) -> str:
    if time_filter["type"] == "named_month":
        month_num = int(time_filter["month"])
        year = time_filter.get("year")
        if year is not None:
            return (
                f"EXTRACT(MONTH FROM {time_field_sql}) = {month_num} "
                f"AND EXTRACT(YEAR FROM {time_field_sql}) = {int(year)}"
            )
        return f"EXTRACT(MONTH FROM {time_field_sql}) = {month_num}"
    raise ValueError(f"Filtro temporal não suportado: {time_filter}")


def infer_time_grouping(question: str) -> Optional[str]:
    q = normalize_text(question)
    if "por dia" in q:
        return "day"
    if "por semana" in q:
        return "week"
    if "por mes" in q:
        return "month"
    if "por ano" in q:
        return "year"
    return None


# ---------------------------------------------------------------------------
# Grafo estrutural: objetos, métricas, contextos e joins.
# Sem classificadores, sem prioridades, sem allowed_contexts semântico.
# ---------------------------------------------------------------------------

DW_OBJECTS: Dict[str, Dict[str, Any]] = {
    "dim_time": {"schema": "analytics", "type": "table", "layer": "dimensional", "status": "available", "description": ""},
    "dim_metric": {"schema": "analytics", "type": "table", "layer": "dimensional", "status": "available", "description": ""},
    "dim_bus": {"schema": "analytics", "type": "table", "layer": "dimensional", "status": "available", "description": ""},
    "dim_route": {"schema": "analytics", "type": "table", "layer": "dimensional", "status": "limited", "description": ""},
    "dim_customer": {"schema": "analytics", "type": "table", "layer": "dimensional", "status": "missing", "description": ""},
    "dim_od_pair": {"schema": "analytics", "type": "table", "layer": "dimensional", "status": "missing", "description": ""},
    "dim_transport_stop": {"schema": "analytics", "type": "table", "layer": "dimensional", "status": "available", "description": ""},
    "fact_metric_value": {"schema": "analytics", "type": "table", "layer": "star_schema", "status": "available", "description": ""},
    "fact_trip": {"schema": "analytics", "type": "table", "layer": "star_schema", "status": "available", "description": ""},
    "fact_vehicle_telemetry": {"schema": "analytics", "type": "table", "layer": "operational", "status": "available", "description": ""},
    "fact_alert": {"schema": "analytics", "type": "table", "layer": "operational", "status": "available", "description": ""},
    "fact_route_completion": {"schema": "analytics", "type": "table", "layer": "operational", "status": "available", "description": ""},
    "etl_run_log": {"schema": "analytics", "type": "table", "layer": "observability", "status": "available", "description": ""},
    "etl_watermark": {"schema": "analytics", "type": "table", "layer": "observability", "status": "available", "description": ""},
    "v_etl_pipeline_health": {"schema": "analytics", "type": "view", "layer": "observability", "status": "available", "description": ""},
    "v_etl_alert_rule_state": {"schema": "analytics", "type": "view", "layer": "observability", "status": "available", "description": ""},
    "v_etl_run_metrics_24h": {"schema": "analytics", "type": "view", "layer": "observability", "status": "available", "description": ""},
}

# Aliases mínimos e descrições vazias para reduzir inteligência semântica.
SEMANTIC_METRICS: Dict[str, Dict[str, Any]] = {
    "bookings": {
        "aliases": ["bookings", "viagens"],
        "base_table": "fact_trip",
        "metric_type": "count_rows",
        "expression_sql": "COUNT(*)",
        "metric_filter_sql": None,
        "required_tables": ["fact_trip"],
        "default_agg": "COUNT",
        "description": "",
    },
    "distance_km": {
        "aliases": ["distance_km", "distancia"],
        "base_table": "fact_trip",
        "metric_type": "direct_column",
        "expression_sql": "SUM(analytics.fact_trip.distance_km)",
        "metric_filter_sql": None,
        "required_tables": ["fact_trip"],
        "default_agg": "SUM",
        "allowed_aggs": ["SUM", "AVG", "MIN", "MAX"],
        "description": "",
    },
    "travel_time_min": {
        "aliases": ["travel_time_min", "tempo"],
        "base_table": "fact_trip",
        "metric_type": "direct_column",
        "expression_sql": "AVG(analytics.fact_trip.travel_time_min)",
        "metric_filter_sql": None,
        "required_tables": ["fact_trip"],
        "default_agg": "AVG",
        "allowed_aggs": ["SUM", "AVG", "MIN", "MAX"],
        "description": "",
    },
    "battery_consumed_kw": {
        "aliases": ["battery_consumed_kw", "bateria", "consumo"],
        "base_table": "fact_trip",
        "metric_type": "direct_column",
        "expression_sql": "SUM(analytics.fact_trip.battery_consumed_kw)",
        "metric_filter_sql": None,
        "required_tables": ["fact_trip"],
        "default_agg": "SUM",
        "allowed_aggs": ["SUM", "AVG", "MIN", "MAX"],
        "description": "",
    },
    "battery_start_kw": {
        "aliases": ["battery_start_kw", "bateria inicial"],
        "base_table": "fact_trip",
        "metric_type": "direct_column",
        "expression_sql": "AVG(analytics.fact_trip.battery_start_kw)",
        "metric_filter_sql": None,
        "required_tables": ["fact_trip"],
        "default_agg": "AVG",
        "allowed_aggs": ["AVG", "MIN", "MAX", "SUM"],
        "description": "",
    },
    "battery_end_kw": {
        "aliases": ["battery_end_kw", "bateria final"],
        "base_table": "fact_trip",
        "metric_type": "direct_column",
        "expression_sql": "AVG(analytics.fact_trip.battery_end_kw)",
        "metric_filter_sql": None,
        "required_tables": ["fact_trip"],
        "default_agg": "AVG",
        "allowed_aggs": ["AVG", "MIN", "MAX", "SUM"],
        "description": "",
    },
    "efficiency_kwh_per_km": {
        "aliases": ["efficiency_kwh_per_km", "eficiencia"],
        "base_table": "fact_trip",
        "metric_type": "derived",
        "expression_sql": "SUM(analytics.fact_trip.battery_consumed_kw) / NULLIF(SUM(analytics.fact_trip.distance_km), 0)",
        "metric_filter_sql": None,
        "required_tables": ["fact_trip"],
        "default_agg": None,
        "allowed_aggs": [],
        "description": "",
    },
    "avg_speed": {
        "aliases": ["avg_speed", "velocidade"],
        "base_table": "fact_vehicle_telemetry",
        "metric_type": "direct_column",
        "expression_sql": "AVG(analytics.fact_vehicle_telemetry.avg_speed)",
        "metric_filter_sql": None,
        "required_tables": ["fact_vehicle_telemetry"],
        "default_agg": "AVG",
        "allowed_aggs": ["AVG", "MIN", "MAX", "SUM"],
        "description": "",
    },
    "avg_battery_pct": {
        "aliases": ["avg_battery_pct", "percentagem bateria"],
        "base_table": "fact_vehicle_telemetry",
        "metric_type": "direct_column",
        "expression_sql": "AVG(analytics.fact_vehicle_telemetry.avg_battery_pct)",
        "metric_filter_sql": None,
        "required_tables": ["fact_vehicle_telemetry"],
        "default_agg": "AVG",
        "allowed_aggs": ["AVG", "MIN", "MAX", "SUM"],
        "description": "",
    },
    "alert_count": {
        "aliases": ["alert_count", "alertas"],
        "base_table": "fact_alert",
        "metric_type": "count_rows",
        "expression_sql": "COUNT(analytics.fact_alert.alert_id)",
        "metric_filter_sql": None,
        "required_tables": ["fact_alert"],
        "default_agg": "COUNT",
        "allowed_aggs": ["COUNT"],
        "description": "",
    },
    "watermark_lag_minutes": {
        "aliases": ["watermark_lag_minutes", "lag"],
        "base_table": "v_etl_pipeline_health",
        "metric_type": "direct_column",
        "expression_sql": "MAX(analytics.v_etl_pipeline_health.watermark_lag_minutes)",
        "metric_filter_sql": None,
        "required_tables": ["v_etl_pipeline_health"],
        "default_agg": "MAX",
        "allowed_aggs": ["MAX"],
        "description": "",
    },
}

SEMANTIC_CONTEXTS: Dict[str, Dict[str, Any]] = {
    "time": {
        "aliases": ["por dia", "por semana", "por mes", "por ano", "fevereiro", "janeiro", "marco"],
        "table": "dim_time",
        "status": "available",
        "group_fields": {
            "default": "analytics.dim_time.utc_date",
            "day": "analytics.dim_time.utc_date",
            "week": "analytics.dim_time.iso_week",
            "month": "analytics.dim_time.month_of_year",
            "year": "analytics.dim_time.calendar_year",
        },
        "description": "",
    },
    "bus": {
        "aliases": ["por autocarro", "autocarro", "veiculo", "veículo", "bus"],
        "table": "dim_bus",
        "status": "available",
        "group_fields": {"default": "analytics.dim_bus.bus_id"},
        "description": "",
    },
    "route": {
        "aliases": ["por rota", "rota", "route"],
        "table": "dim_route",
        "status": "limited",
        "group_fields": {"default": "analytics.dim_route.route_id"},
        "fact_group_fields": {"fact_route_completion": "analytics.fact_route_completion.route_id"},
        "description": "",
    },
}

JOINS: Dict[Tuple[str, str], str] = {
    ("fact_trip", "dim_bus"): "JOIN analytics.dim_bus ON analytics.fact_trip.bus_key = analytics.dim_bus.bus_key",
    ("fact_trip", "dim_route"): "JOIN analytics.dim_route ON analytics.fact_trip.route_key = analytics.dim_route.route_key",
    ("fact_trip", "dim_time_start"): "JOIN analytics.dim_time ON analytics.fact_trip.start_time_key = analytics.dim_time.time_key",
    ("fact_alert", "dim_time"): "JOIN analytics.dim_time ON DATE(analytics.fact_alert.alert_ts) = analytics.dim_time.utc_date",
    ("fact_vehicle_telemetry", "dim_time"): "JOIN analytics.dim_time ON DATE(analytics.fact_vehicle_telemetry.bucket_ts) = analytics.dim_time.utc_date",
    ("fact_vehicle_telemetry", "dim_bus"): "JOIN analytics.dim_bus ON analytics.fact_vehicle_telemetry.vehicle_id = analytics.dim_bus.bus_id",
    ("fact_route_completion", "dim_route"): "JOIN analytics.dim_route ON analytics.fact_route_completion.route_id = analytics.dim_route.route_id",
    ("fact_route_completion", "dim_time"): "JOIN analytics.dim_time ON DATE(analytics.fact_route_completion.start_ts) = analytics.dim_time.utc_date",
}

BASE_TABLE_CONTEXT_JOINS: Dict[str, Dict[str, Optional[str]]] = {
    "fact_trip": {
        "time": JOINS[("fact_trip", "dim_time_start")],
        "bus": JOINS[("fact_trip", "dim_bus")],
        "route": JOINS[("fact_trip", "dim_route")],
    },
    "fact_vehicle_telemetry": {
        "time": JOINS[("fact_vehicle_telemetry", "dim_time")],
        "bus": JOINS[("fact_vehicle_telemetry", "dim_bus")],
    },
    "fact_alert": {"time": JOINS[("fact_alert", "dim_time")]},
    "fact_route_completion": {
        "time": JOINS[("fact_route_completion", "dim_time")],
        "route": JOINS[("fact_route_completion", "dim_route")],
    },
    "v_etl_pipeline_health": {},
    "etl_run_log": {},
}


def infer_requested_aggregation(question: str) -> Optional[str]:
    q = normalize_text(question)
    if any(w in q for w in ["media", "average", "avg"]):
        return "AVG"
    if any(w in q for w in ["total", "soma", "volume"]):
        return "SUM"
    if any(w in q for w in ["numero", "quantos", "quantas", "count"]):
        return "COUNT"
    if any(w in q for w in ["maximo", "maior", "max"]):
        return "MAX"
    if any(w in q for w in ["minimo", "menor", "min"]):
        return "MIN"
    return None


def get_supported_aggs(metric: Dict[str, Any]) -> List[str]:
    explicit = metric.get("allowed_aggs")
    if explicit is not None:
        return [str(agg).upper() for agg in explicit]
    if metric.get("metric_type") == "count_rows":
        return ["COUNT"]
    default_agg = str(metric.get("default_agg") or "").upper()
    return [default_agg] if default_agg else []


def resolve_metric_aggregation(metric: Dict[str, Any], question: Optional[str]) -> Optional[str]:
    default_agg = str(metric.get("default_agg") or "").upper() or None
    requested_agg = infer_requested_aggregation(question or "")
    if requested_agg and requested_agg in get_supported_aggs(metric):
        return requested_agg
    return default_agg


def replace_outer_aggregation(expression_sql: str, agg: Optional[str]) -> str:
    if not expression_sql or not agg:
        return expression_sql
    match = re.match(r"^\s*(SUM|AVG|COUNT|MIN|MAX)\s*\((.*)\)\s*$", expression_sql.strip(), flags=re.I | re.S)
    if not match:
        return expression_sql
    return f"{agg}({match.group(2).strip()})"


def build_metric_select_expression(metric: Dict[str, Any], question: Optional[str]) -> Tuple[str, Optional[str]]:
    expression_sql = metric.get("expression_sql")
    resolved_agg = resolve_metric_aggregation(metric, question)
    if metric.get("metric_type") == "derived":
        return expression_sql, resolved_agg
    return replace_outer_aggregation(expression_sql, resolved_agg), resolved_agg


def get_context_status(context_name: str) -> str:
    return SEMANTIC_CONTEXTS.get(context_name, {}).get("status", "available")


def get_metric(metric_name: str) -> Dict[str, Any]:
    return SEMANTIC_METRICS.get(metric_name, {})


def get_available_contexts_for_metric(metric_name: str) -> List[str]:
    """Compatibilidade. No cenário 1 estrutural, os contextos vêm dos joins, não de allowed_contexts."""
    metric = get_metric(metric_name)
    base_table = metric.get("base_table")
    return [ctx for ctx in BASE_TABLE_CONTEXT_JOINS.get(base_table, {}) if get_context_status(ctx) != "missing"]


def get_context_group_field(context_name: str, granularity: str = "default") -> Optional[str]:
    ctx = SEMANTIC_CONTEXTS.get(context_name)
    if not ctx:
        return None
    fields = ctx.get("group_fields", {})
    return fields.get(granularity, fields.get("default"))


def get_context_group_field_for_base_table(context_name: str, base_table: str, granularity: str = "default") -> Optional[str]:
    ctx = SEMANTIC_CONTEXTS.get(context_name)
    if not ctx:
        return None
    fact_fields = ctx.get("fact_group_fields", {})
    if base_table in fact_fields:
        return fact_fields[base_table]
    return get_context_group_field(context_name, granularity)


def find_metric_candidates(question: str, top_k: int = 5) -> List[Dict[str, Any]]:
    q = normalize_text(question)
    candidates = []
    for metric_name, metric_info in SEMANTIC_METRICS.items():
        score = score_alias_match(q, metric_info.get("aliases", []))
        if score > 0:
            candidates.append({
                "metric_name": metric_name,
                "score": score,
                "base_table": metric_info.get("base_table"),
                "default_agg": metric_info.get("default_agg"),
                "description": metric_info.get("description", ""),
            })
    return sorted(candidates, key=lambda x: x["score"], reverse=True)[:top_k]


def find_context_candidates(question: str) -> List[Dict[str, Any]]:
    q = normalize_text(question)
    candidates = []

    for context_name, context_info in SEMANTIC_CONTEXTS.items():
        best_alias = None
        best_score = 0.0

        for alias in context_info.get("aliases", []):
            alias_norm = normalize_text(alias)
            if not alias_norm:
                continue

            if alias_norm in q:
                best_alias = alias
                best_score = 1.0
                break

        if best_alias:
            candidates.append({
                "context_name": context_name,
                "score": best_score,
                "status": context_info.get("status"),
                "table": context_info.get("table"),
                "matched_alias": best_alias,
            })

    return sorted(candidates, key=lambda x: x["score"], reverse=True)


def _resolve_native_time_field(base_table: str) -> Optional[str]:
    return {
        "fact_trip": "analytics.fact_trip.trip_start_ts",
        "fact_vehicle_telemetry": "analytics.fact_vehicle_telemetry.bucket_ts",
        "fact_alert": "analytics.fact_alert.alert_ts",
        "fact_route_completion": "analytics.fact_route_completion.start_ts",
        "etl_run_log": "analytics.etl_run_log.started_at",
    }.get(base_table)


def _build_post_aggregation(metric_name: str, question: Optional[str]) -> Dict[str, Any]:
    # Baseline estrutural: não interpreta ranking/top-N.
    return {}


def build_subgraph_from_signals(
    metric_name: str,
    contexts: Optional[List[str]] = None,
    question: Optional[str] = None,
    prefer_trip_time: str = "start",
) -> Dict[str, Any]:
    metric = get_metric(metric_name)
    if not metric:
        return {
            "metric_name": metric_name,
            "tables": [],
            "joins": [],
            "group_by_fields": [],
            "select_fields": [],
            "where_clauses": [],
            "warnings": [f"Métrica desconhecida: {metric_name}"],
            "post_aggregation": {},
        }

    contexts = list(dict.fromkeys(contexts or []))
    time_filter = infer_time_filter(question or "")
    time_grouping = infer_time_grouping(question or "")

    base_table = metric["base_table"]
    tables = set(metric.get("required_tables", []))
    joins: List[str] = []
    group_by_fields: List[str] = []
    select_fields: List[Dict[str, str]] = []
    where_clauses: List[str] = []
    warnings: List[str] = []
    valid_contexts: List[str] = []

    metric_expression_sql, resolved_aggregation = build_metric_select_expression(metric, question)
    select_fields.append({"alias": metric_name, "sql": metric_expression_sql})

    # Contextos só são aceites se houver join estrutural direto a partir da tabela base.
    for context_name in contexts:
        join_sql = BASE_TABLE_CONTEXT_JOINS.get(base_table, {}).get(context_name)
        if not join_sql:
            continue
        status = get_context_status(context_name)
        if status == "missing":
            warnings.append(f"O contexto '{context_name}' está indisponível no DW.")
            continue
        if status == "limited":
            warnings.append(f"O contexto '{context_name}' está limitado no DW.")

        valid_contexts.append(context_name)
        context_table = SEMANTIC_CONTEXTS.get(context_name, {}).get("table")
        if context_table:
            tables.add(context_table)
        if join_sql not in joins:
            joins.append(join_sql)

        granularity = time_grouping if context_name == "time" and time_grouping else "default"
        field_sql = get_context_group_field_for_base_table(context_name, base_table, granularity)
        if field_sql:
            group_by_fields.append(field_sql)
            alias = f"time_{granularity}" if context_name == "time" and granularity != "default" else context_name
            select_fields.append({"alias": alias, "sql": field_sql})

    # Filtro temporal explícito: usado para construir a estrutura, mas pode não ser enviado ao LLM
    # dependendo do prompt usado no cenário 1.
    if time_filter:
        time_field_sql = _resolve_native_time_field(base_table)
        if time_field_sql:
            where_clauses.append(time_filter_to_sql(time_filter, time_field_sql))
        else:
            join_sql = BASE_TABLE_CONTEXT_JOINS.get(base_table, {}).get("time")
            if join_sql:
                tables.add("dim_time")
                if join_sql not in joins:
                    joins.append(join_sql)
                where_clauses.append(time_filter_to_sql(time_filter, "analytics.dim_time.utc_date"))
        if "time" not in valid_contexts:
            valid_contexts.append("time")

    return {
        "metric_name": metric_name,
        "base_table": base_table,
        "metric_expression": metric_expression_sql,
        "metric_filter_sql": metric.get("metric_filter_sql"),
        "resolved_aggregation": resolved_aggregation,
        "tables": sorted(tables),
        "joins": list(dict.fromkeys(joins)),
        "group_by_fields": list(dict.fromkeys(group_by_fields)),
        "select_fields": select_fields,
        "where_clauses": list(dict.fromkeys(where_clauses)),
        "valid_contexts": list(dict.fromkeys(valid_contexts)),
        "warnings": warnings,
        "time_filter": time_filter,
        "post_aggregation": {},
    }


def render_subgraph_as_text(subgraph: Dict[str, Any]) -> str:
    if not subgraph:
        return "Subgrafo vazio."
    lines = []
    if subgraph.get("metric_name"):
        lines.append(f"Métrica: {subgraph['metric_name']}")
    if subgraph.get("base_table"):
        lines.append(f"Tabela base: {subgraph['base_table']}")
    if subgraph.get("tables"):
        lines.append(f"Tabelas autorizadas: {', '.join(subgraph['tables'])}")
    if subgraph.get("joins"):
        lines.append("Joins autorizados:")
        for join_sql in subgraph["joins"]:
            lines.append(f"  - {join_sql}")
    return "\n".join(lines)
