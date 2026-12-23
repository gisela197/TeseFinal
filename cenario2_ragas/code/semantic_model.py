import json
import os
import re
import unicodedata
from typing import Any, Dict, List, Optional, Tuple

CONFIG_DIR = os.path.join(os.path.dirname(__file__), "config")
DEFAULT_SCHEMA = "analytics"


def _load_json_config(filename: str, default: Dict[str, Any]) -> Dict[str, Any]:
    path = os.path.join(CONFIG_DIR, filename)
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return default
    except json.JSONDecodeError as exc:
        raise ValueError(f"Configuração inválida em {path}: {exc}") from exc


_SEMANTIC_RULES = _load_json_config("semantic_rules.json", {})
_CLASSIFIER_POLICY = _load_json_config("classifier_policy.json", {})
_INTENT_PATTERNS = _load_json_config("intent_patterns.json", {})
_SEMANTIC_OVERRIDES = _load_json_config("semantic_overrides.json", {})

SEMANTIC_METRICS: Dict[str, Dict[str, Any]] = _load_json_config("semantic_metrics.json", {})
SEMANTIC_CONTEXTS: Dict[str, Dict[str, Any]] = _load_json_config("semantic_contexts.json", {})
DW_OBJECTS: Dict[str, Dict[str, Any]] = {}
JOINS: Dict[Tuple[str, str], str] = {}
BASE_TABLE_CONTEXT_JOINS: Dict[str, Dict[str, Optional[str]]] = {}
DB_METADATA: Dict[str, Any] = {}


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")
    text = re.sub(r"[^\w\s/%-]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _clamp_score(score: Any) -> float:
    try:
        value = float(score)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(value, 1.0))


def _list_map(raw: Dict[str, Any]) -> Dict[str, List[str]]:
    result: Dict[str, List[str]] = {}
    for key, values in (raw or {}).items():
        if values is None:
            result[str(key)] = []
        elif isinstance(values, str):
            result[str(key)] = [values]
        else:
            result[str(key)] = [str(v) for v in values]
    return result


METRIC_CLASSIFIERS = _list_map(_CLASSIFIER_POLICY.get("metric_classifiers", {}))
CONTEXT_CLASSIFIERS = _list_map(_CLASSIFIER_POLICY.get("context_classifiers", {}))
DW_OBJECT_CLASSIFIERS = _list_map(_CLASSIFIER_POLICY.get("dw_object_classifiers", {}))
CLASSIFIER_PRIORITY_WEIGHTS = {
    str(k): float(v) for k, v in (_CLASSIFIER_POLICY.get("classifier_priority_weights", {}) or {}).items()
}
CONTEXT_PRIORITY = {str(k): float(v) for k, v in (_CLASSIFIER_POLICY.get("context_priority", {}) or {}).items()}
METRIC_DYNAMIC_WEIGHTS = sorted(
    _CLASSIFIER_POLICY.get("metric_dynamic_weights", []),
    key=lambda p: float(p.get("min_lexical", 0.0)),
    reverse=True,
)

_THRESHOLDS = _CLASSIFIER_POLICY.get("thresholds", {}) or {}
CLASSIFIER_LEXICAL_THRESHOLD = float(_THRESHOLDS.get("classifier_lexical_threshold", 0.65))
CONTEXT_MIN_EMBEDDING_WITHOUT_LEXICAL = float(_THRESHOLDS.get("context_min_embedding_without_lexical", 0.45))
CONTEXT_MIN_PRIORITY_WITHOUT_LEXICAL = float(_THRESHOLDS.get("context_min_priority_without_lexical", 0.75))
CONTEXT_SELECTION_MIN_SCORE_WITHOUT_LEXICAL = float(_THRESHOLDS.get("context_selection_min_score_without_lexical", 0.55))

CLASSIFIER_EXPLANATIONS = {
    "C1_primary": "classe/métrica central das queries analíticas do domínio",
    "C1_secondary": "classe/métrica analítica relevante, mas secundária",
    "C2": "objeto com elevada cardinalidade/crescimento de dados",
    "C3": "classe/contexto frequentemente usado com C1 para responder a queries do domínio",
}


def get_metric_classifiers(metric_name: str) -> List[str]:
    return list(METRIC_CLASSIFIERS.get(metric_name, []))


def get_context_classifiers(context_name: str) -> List[str]:
    return list(CONTEXT_CLASSIFIERS.get(context_name, []))


def get_dw_object_classifiers(object_name: str) -> List[str]:
    return list(DW_OBJECT_CLASSIFIERS.get(object_name, []))


def classifier_priority_score(classifiers: Any) -> float:
    classes = set(classifiers or [])
    return round(min(sum(CLASSIFIER_PRIORITY_WEIGHTS.get(c, 0.0) for c in classes), 1.0), 3)


def metric_classifier_priority(metric_name: str) -> float:
    return classifier_priority_score(get_metric_classifiers(metric_name))


def context_classifier_priority(context_name: str) -> float:
    return round(CONTEXT_PRIORITY.get(context_name, classifier_priority_score(get_context_classifiers(context_name))), 3)


def explain_classifiers(classifiers: Any) -> List[str]:
    return [CLASSIFIER_EXPLANATIONS.get(c, c) for c in sorted(set(classifiers or []))]


def has_analytical_classifiers(metric_name: str) -> bool:
    return bool(set(get_metric_classifiers(metric_name)) & {"C1_primary", "C1_secondary", "C3"})


def classify_dw_object(object_name: str) -> Dict[str, Any]:
    classifiers = get_dw_object_classifiers(object_name)
    priority = classifier_priority_score(classifiers)
    return {
        "classifiers": classifiers,
        "classifier_priority": priority,
        "priority_score": priority,
        "classifier_explanations": explain_classifiers(classifiers),
    }


def classify_metric(metric_name: str, metric_info: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    classifiers = get_metric_classifiers(metric_name)
    priority = classifier_priority_score(classifiers)
    return {
        "classifiers": classifiers,
        "classifier_priority": priority,
        "priority_score": priority,
        "classifier_explanations": explain_classifiers(classifiers),
    }


def classify_context(context_name: str) -> Dict[str, Any]:
    classifiers = get_context_classifiers(context_name)
    priority = context_classifier_priority(context_name)
    return {
        "classifiers": classifiers,
        "classifier_priority": priority,
        "priority_score": priority,
        "classifier_explanations": explain_classifiers(classifiers),
    }


def _infer_layer(name: str) -> str:
    if name.startswith("dim_"):
        return "dimensional"
    if name.startswith("fact_"):
        return "star_schema"
    if name.startswith("etl_") or name.startswith("v_etl_"):
        return "observability"
    if name.startswith("v_"):
        return "view"
    if "metrics" in name:
        return "raw_metrics"
    return "unknown"


def _infer_object_type(name: str, info: Dict[str, Any]) -> str:
    raw_type = str(info.get("type") or info.get("table_type") or "").lower()
    if "view" in raw_type or name.startswith("v_"):
        return "view"
    return "table"


def _normalise_metadata_tables(db_metadata: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    tables = db_metadata.get("tables", {}) if db_metadata else {}
    columns = db_metadata.get("columns", {}) if db_metadata else {}

    if isinstance(tables, list):
        result: Dict[str, Dict[str, Any]] = {}
        for table in tables:
            if isinstance(table, str):
                result[table] = {"table_name": table, "columns": columns.get(table, [])}
            elif isinstance(table, dict):
                table_name = table.get("table_name") or table.get("name")
                if table_name:
                    item = dict(table)
                    item.setdefault("columns", columns.get(table_name, []))
                    result[str(table_name)] = item
        return result

    if isinstance(tables, dict):
        result = {}
        for table_name, table_info in tables.items():
            item = dict(table_info or {})
            item.setdefault("columns", columns.get(table_name, []))
            result[str(table_name)] = item
        return result

    return {}


def _objects_referenced_by_semantics(schema: str = DEFAULT_SCHEMA) -> Dict[str, Dict[str, Any]]:
    objects: Dict[str, Dict[str, Any]] = {}
    for metric in SEMANTIC_METRICS.values():
        for table in metric.get("required_tables", []) or []:
            objects.setdefault(table, {
                "schema": schema,
                "type": "table",
                "layer": _infer_layer(table),
                "status": "available",
                "description": f"Objeto {schema}.{table} inferido automaticamente a partir das métricas semânticas.",
                "columns": [],
            })
        base_table = metric.get("base_table")
        if base_table:
            objects.setdefault(base_table, {
                "schema": schema,
                "type": "table",
                "layer": _infer_layer(base_table),
                "status": "available",
                "description": f"Objeto {schema}.{base_table} inferido automaticamente a partir da tabela base da métrica.",
                "columns": [],
            })
    for ctx in SEMANTIC_CONTEXTS.values():
        table = ctx.get("table")
        if table:
            objects.setdefault(table, {
                "schema": schema,
                "type": "table",
                "layer": _infer_layer(table),
                "status": ctx.get("status", "available"),
                "description": f"Objeto {schema}.{table} inferido automaticamente a partir dos contextos semânticos.",
                "columns": [],
            })
    return objects


def build_dw_objects_from_metadata(db_metadata: Dict[str, Any], schema: str = DEFAULT_SCHEMA) -> Dict[str, Dict[str, Any]]:
    metadata_tables = _normalise_metadata_tables(db_metadata)
    if metadata_tables:
        objects: Dict[str, Dict[str, Any]] = {}
        for table_name, table_info in metadata_tables.items():
            objects[table_name] = {
                "schema": schema,
                "type": _infer_object_type(table_name, table_info),
                "layer": _infer_layer(table_name),
                "status": "available",
                "description": f"Objeto {schema}.{table_name} inferido automaticamente dos metadados da base de dados.",
                "columns": table_info.get("columns", []),
                "row_count": table_info.get("row_count"),
            }
    else:
        objects = _objects_referenced_by_semantics(schema=schema)

    for object_name, override in (_SEMANTIC_OVERRIDES.get("object_overrides", {}) or {}).items():
        if object_name in objects:
            objects[object_name].update(override)
    return objects


def _normalise_foreign_keys(db_metadata: Dict[str, Any]) -> List[Dict[str, str]]:
    fks = db_metadata.get("foreign_keys", []) if db_metadata else []
    normalised: List[Dict[str, str]] = []
    for fk in fks:
        source_table = fk.get("source_table") or fk.get("table_name") or fk.get("from_table")
        source_column = fk.get("source_column") or fk.get("column_name") or fk.get("from_column")
        target_table = fk.get("target_table") or fk.get("foreign_table_name") or fk.get("to_table")
        target_column = fk.get("target_column") or fk.get("foreign_column_name") or fk.get("to_column")
        if source_table and source_column and target_table and target_column:
            normalised.append({
                "source_table": str(source_table),
                "source_column": str(source_column),
                "target_table": str(target_table),
                "target_column": str(target_column),
            })
    return normalised


def build_joins_from_metadata(db_metadata: Dict[str, Any], schema: str = DEFAULT_SCHEMA) -> Dict[Tuple[str, str], str]:
    joins: Dict[Tuple[str, str], str] = {}
    for fk in _normalise_foreign_keys(db_metadata):
        source_table = fk["source_table"]
        target_table = fk["target_table"]
        source_column = fk["source_column"]
        target_column = fk["target_column"]
        joins[(source_table, target_table)] = (
            f"JOIN {schema}.{target_table} ON {schema}.{source_table}.{source_column} = {schema}.{target_table}.{target_column}"
        )
    return joins


def _find_fk_join(base_table: str, target_table: str) -> Optional[str]:
    return JOINS.get((base_table, target_table)) or JOINS.get((target_table, base_table))


def build_base_table_context_joins() -> Dict[str, Dict[str, Optional[str]]]:
    result: Dict[str, Dict[str, Optional[str]]] = {}
    semantic_join_overrides = _SEMANTIC_OVERRIDES.get("semantic_joins", {}) or {}
    for metric in SEMANTIC_METRICS.values():
        base_table = metric.get("base_table")
        if not base_table:
            continue
        result.setdefault(base_table, {})
        for ctx_name, ctx in SEMANTIC_CONTEXTS.items():
            ctx_table = ctx.get("table")
            key = f"{base_table}.{ctx_name}"
            if key in semantic_join_overrides:
                override = semantic_join_overrides[key]
                result[base_table][ctx_name] = override.get("join_sql") if isinstance(override, dict) else override
            elif ctx_table:
                result[base_table][ctx_name] = _find_fk_join(base_table, ctx_table)
        if metric.get("metric_type") == "metric_dimension_filtered" or "dim_metric" in (metric.get("required_tables", []) or []):
            result[base_table]["__metric_dimension__"] = _find_fk_join(base_table, "dim_metric")
    return result


def enrich_semantic_objects() -> None:
    for obj_name, obj_info in DW_OBJECTS.items():
        obj_info.update(classify_dw_object(obj_name))
    for metric_name, metric_info in SEMANTIC_METRICS.items():
        metric_info.update(classify_metric(metric_name, metric_info))
    for ctx_name, ctx_info in SEMANTIC_CONTEXTS.items():
        ctx_info.update(classify_context(ctx_name))


def initialise_semantic_model_from_metadata(db_metadata: Optional[Dict[str, Any]], schema: str = DEFAULT_SCHEMA) -> None:
    global DW_OBJECTS, JOINS, BASE_TABLE_CONTEXT_JOINS, DB_METADATA
    DB_METADATA = db_metadata or {}
    DW_OBJECTS = build_dw_objects_from_metadata(DB_METADATA, schema=schema)
    JOINS = build_joins_from_metadata(DB_METADATA, schema=schema)
    BASE_TABLE_CONTEXT_JOINS = build_base_table_context_joins()
    enrich_semantic_objects()


def set_dw_objects(objects: Dict[str, Dict[str, Any]]) -> None:
    global DW_OBJECTS
    DW_OBJECTS = objects or {}
    enrich_semantic_objects()


def score_alias_match(question_norm: str, aliases: List[str]) -> float:
    if not aliases:
        return 0.0
    best_score = 0.0
    question_tokens = set(question_norm.split())
    alias_rules = _SEMANTIC_RULES.get("alias_match", {}) or {}
    generic_aliases = {normalize_text(x) for x in _SEMANTIC_RULES.get("generic_aliases", [])}
    for alias in aliases:
        alias_norm = normalize_text(alias)
        if not alias_norm:
            continue
        alias_tokens = set(alias_norm.split())
        if not alias_tokens:
            continue
        specificity = min(
            len(alias_tokens) * float(alias_rules.get("specificity_bonus_per_token", 0.03)),
            float(alias_rules.get("specificity_bonus_max", 0.12)),
        )
        penalty = float(alias_rules.get("generic_penalty", 0.05)) if alias_norm in generic_aliases else 0.0
        if alias_norm == question_norm:
            score = 1.0 + specificity - penalty
        elif alias_norm in question_norm:
            coverage = len(alias_tokens & question_tokens) / len(alias_tokens)
            score = float(alias_rules.get("substring_base", 0.80)) + float(alias_rules.get("substring_coverage_weight", 0.10)) * coverage + specificity - penalty
        else:
            overlap = len(alias_tokens & question_tokens) / len(alias_tokens)
            score = overlap * float(alias_rules.get("overlap_weight", 0.65)) + specificity - penalty
        best_score = max(best_score, score)
    return round(_clamp_score(best_score), 3)


_CONTEXT_STOPWORDS = set(_SEMANTIC_RULES.get("context_stopwords", []))


def _content_tokens(text: str) -> set[str]:
    return {t for t in normalize_text(text).split() if t and t not in _CONTEXT_STOPWORDS}


def score_context_alias_match(question_norm: str, aliases: List[str]) -> float:
    if not aliases:
        return 0.0
    best_score = 0.0
    q_tokens = _content_tokens(question_norm)
    rules = _SEMANTIC_RULES.get("context_alias_match", {}) or {}
    for alias in aliases:
        alias_norm = normalize_text(alias)
        alias_tokens = _content_tokens(alias_norm)
        if not alias_tokens:
            continue
        if alias_norm in question_norm:
            best_score = max(best_score, float(rules.get("substring_score", 0.98)))
            continue
        overlap = len(alias_tokens & q_tokens) / len(alias_tokens)
        if overlap >= 1.0:
            best_score = max(best_score, float(rules.get("full_overlap_score", 0.90)))
        elif overlap >= float(rules.get("partial_overlap_min", 0.67)) and len(alias_tokens) >= 2:
            best_score = max(best_score, float(rules.get("partial_overlap_score", 0.70)))
    return round(_clamp_score(best_score), 3)


def get_retrieval_mode() -> str:
    return str(_CLASSIFIER_POLICY.get("retrieval_mode", "embedding_only"))


def get_dynamic_embedding_weights(embedding_score: float) -> Tuple[float, float, float]:
    embedding_score = _clamp_score(embedding_score)
    policies = sorted(
        _CLASSIFIER_POLICY.get("embedding_dynamic_weights", []),
        key=lambda p: float(p.get("min_embedding", 0.0)),
        reverse=True,
    )
    for policy in policies:
        if embedding_score >= float(policy.get("min_embedding", 0.0)):
            weights = policy.get("weights", {})
            return 0.0, float(weights.get("embedding", 0.70)), float(weights.get("classifier", 0.30))
    return 0.0, 0.70, 0.30


def get_dynamic_metric_weights(lexical_score: float) -> Tuple[float, float, float]:
    lexical_score = _clamp_score(lexical_score)
    for policy in METRIC_DYNAMIC_WEIGHTS:
        if lexical_score >= float(policy.get("min_lexical", 0.0)):
            weights = policy.get("weights", {})
            return float(weights.get("lexical", 0.0)), float(weights.get("embedding", 0.0)), float(weights.get("classifier", 0.0))
    return 0.60, 0.30, 0.10


def get_context_score_weights() -> Tuple[float, float, float]:
    weights = _CLASSIFIER_POLICY.get("context_score_weights", {}) or {}
    return float(weights.get("lexical", 0.0)), float(weights.get("embedding", 0.70)), float(weights.get("classifier", 0.30))


def get_context_filter_thresholds() -> Tuple[float, float]:
    return CONTEXT_MIN_EMBEDDING_WITHOUT_LEXICAL, CONTEXT_MIN_PRIORITY_WITHOUT_LEXICAL


def get_c3_dimensional_intent_bonus() -> float:
    return float((_CLASSIFIER_POLICY.get("bonuses", {}) or {}).get("c3_dimensional_intent", 0.05))


def has_dimensional_intent(question: str) -> bool:
    q = normalize_text(question)
    triggers = _INTENT_PATTERNS.get("dimensional_intent_triggers", [])
    return any(normalize_text(trigger) in q for trigger in triggers)


def infer_time_granularity(question_norm: str) -> str:
    rules = _SEMANTIC_RULES.get("time_granularity_keywords", {}) or {}
    q = normalize_text(question_norm)
    for granularity, keywords in rules.items():
        if granularity == "default":
            continue
        if any(normalize_text(k) in q for k in keywords):
            return granularity
    return str(rules.get("default", "day"))


def infer_time_grouping(question: str) -> Optional[str]:
    q = normalize_text(question)
    for granularity, phrases in (_SEMANTIC_RULES.get("time_grouping_phrases", {}) or {}).items():
        if any(normalize_text(p) in q for p in phrases):
            return granularity
    return None


def infer_requested_aggregation(question: str, metric_info: Dict[str, Any]) -> Optional[str]:
    q = f" {normalize_text(question)} "
    for agg, keywords in (_SEMANTIC_RULES.get("aggregation_keywords", {}) or {}).items():
        for keyword in keywords:
            kn = normalize_text(keyword)
            if kn and f" {kn} " in q:
                return agg
    return metric_info.get("default_agg")


def resolve_metric_aggregation(question: str, metric_info: Dict[str, Any]) -> Optional[str]:
    if metric_info.get("metric_type") == "derived":
        return metric_info.get("default_agg")
    requested = infer_requested_aggregation(question, metric_info)
    allowed = metric_info.get("allowed_aggs", []) or []
    if requested and (not allowed or requested in allowed):
        return requested
    return metric_info.get("default_agg")


def build_metric_expression(metric_name: str, metric_info: Dict[str, Any], question: str) -> str:
    metric_type = metric_info.get("metric_type")
    if metric_type == "derived":
        expression_sql = metric_info.get("expression_sql")
        if not expression_sql:
            raise ValueError(f"Métrica derivada '{metric_name}' sem expression_sql.")
        return expression_sql
    if metric_type == "count_rows":
        return "COUNT(*)"
    value_field_sql = metric_info.get("value_field_sql")
    agg = resolve_metric_aggregation(question, metric_info)
    if not value_field_sql or not agg:
        raise ValueError(f"Métrica '{metric_name}' sem value_field_sql ou agregação resolvida.")
    return f"{agg}({value_field_sql})"


def get_metric(metric_name: str) -> Dict[str, Any]:
    return SEMANTIC_METRICS.get(metric_name, {})


def get_context_status(context_name: str) -> str:
    return SEMANTIC_CONTEXTS.get(context_name, {}).get("status", "available")


def get_available_contexts_for_metric(metric_name: str) -> List[str]:
    metric = get_metric(metric_name)
    return [ctx for ctx in metric.get("allowed_contexts", []) if get_context_status(ctx) != "missing"]


def get_context_group_field(context_name: str, granularity: str = "default") -> Optional[str]:
    ctx = SEMANTIC_CONTEXTS.get(context_name)
    if not ctx:
        return None
    fields = ctx.get("group_fields", {})
    return fields.get(granularity if context_name == "time" else "default", fields.get("default"))


def get_context_group_field_for_base_table(context_name: str, base_table: str, granularity: str = "default") -> Optional[str]:
    ctx = SEMANTIC_CONTEXTS.get(context_name)
    if not ctx:
        return None
    fact_fields = ctx.get("fact_group_fields", {})
    return fact_fields.get(base_table) or get_context_group_field(context_name, granularity)


def _table_columns(table_name: str) -> List[str]:
    info = _normalise_metadata_tables(DB_METADATA).get(table_name, {})
    columns = info.get("columns", [])
    if columns and isinstance(columns[0], dict):
        return [str(c.get("column_name") or c.get("name")) for c in columns if c.get("column_name") or c.get("name")]
    return [str(c) for c in columns]


def detect_time_column(base_table: str) -> Optional[str]:
    configured = (_SEMANTIC_OVERRIDES.get("time_columns", {}) or {}).get(base_table)
    if configured:
        return f"{DEFAULT_SCHEMA}.{base_table}.{configured}"
    for col in _table_columns(base_table):
        if any(token in col.lower() for token in ["date", "time", "ts", "created_at", "started_at"]):
            return f"{DEFAULT_SCHEMA}.{base_table}.{col}"
    return None


def infer_time_filter(question: str) -> Optional[Dict[str, Any]]:
    q = normalize_text(question)
    rules = _SEMANTIC_RULES.get("time_filter", {}) or {}
    for month_name, month_num in {str(k): int(v) for k, v in (rules.get("months", {}) or {}).items()}.items():
        mn = normalize_text(month_name)
        if f" {mn} " in f" {q} " or f"mes de {mn}" in q:
            year_match = re.search(r"\b(19\d{2}|20\d{2}|21\d{2})\b", q)
            return {"type": "named_month", "month": month_num, "year": int(year_match.group(1)) if year_match else None}
    for keyword, reference in {normalize_text(k): v for k, v in (rules.get("point_references", {}) or {}).items()}.items():
        if re.search(rf"\b{re.escape(keyword)}\b", q):
            return {"type": "point", "reference": reference}
    return None


def time_filter_to_sql(time_filter: Dict[str, Any], time_field_sql: str) -> str:
    if time_filter["type"] == "named_month":
        month_num = time_filter["month"]
        year = time_filter.get("year")
        if year is not None:
            return f"EXTRACT(MONTH FROM {time_field_sql}) = {month_num} AND EXTRACT(YEAR FROM {time_field_sql}) = {year}"
        return f"EXTRACT(MONTH FROM {time_field_sql}) = {month_num}"
    if time_filter["type"] == "point":
        if time_filter["reference"] == "today":
            return f"{time_field_sql}::date = CURRENT_DATE"
        if time_filter["reference"] == "yesterday":
            return f"{time_field_sql}::date = CURRENT_DATE - INTERVAL '1 day'"
    raise ValueError(f"Filtro temporal não suportado: {time_filter}")


def infer_limit_from_question(question: str) -> Optional[int]:
    match = re.search(r"\btop\s+(\d+)\b", normalize_text(question))
    return int(match.group(1)) if match else None


def _question_contains_any_keyword(question_norm: str, keywords: List[str]) -> bool:
    padded = f" {question_norm} "
    return any(f" {normalize_text(k)} " in padded for k in keywords if normalize_text(k))


def infer_ranking(question: str, metric_alias: str) -> Dict[str, Any]:
    q = normalize_text(question)
    agg_keywords = _SEMANTIC_RULES.get("aggregation_keywords", {}) or {}
    limit = infer_limit_from_question(question)
    if limit or _question_contains_any_keyword(q, agg_keywords.get("MAX", []) + ["mais", "melhor"]):
        return {"order_by_alias": metric_alias, "direction": "DESC", "limit": limit or 1}
    if _question_contains_any_keyword(q, agg_keywords.get("MIN", []) + ["menos", "pior"]):
        return {"order_by_alias": metric_alias, "direction": "ASC", "limit": limit or 1}
    return {}


def find_metric_candidates(question: str, top_k: int = 5) -> List[Dict[str, Any]]:
    q = normalize_text(question)
    candidates: List[Dict[str, Any]] = []
    for metric_name, metric_info in SEMANTIC_METRICS.items():
        score = score_alias_match(q, metric_info.get("aliases", []))
        if score > 0:
            candidates.append({
                "metric_name": metric_name,
                "score": score,
                "lexical_score": score,
                "embedding_score": 0.0,
                "base_table": metric_info.get("base_table"),
                "default_agg": metric_info.get("default_agg"),
                "description": metric_info.get("description", ""),
                "classifiers": list(metric_info.get("classifiers", [])),
                "classifier_priority": metric_info.get("classifier_priority", 0.0),
                "classifier_explanations": metric_info.get("classifier_explanations", []),
                "has_analytical_classifiers": has_analytical_classifiers(metric_name),
            })
    candidates.sort(key=lambda x: (x["score"], x.get("classifier_priority", 0.0)), reverse=True)
    return candidates[:top_k]


def find_context_candidates(question: str) -> List[Dict[str, Any]]:
    q = normalize_text(question)
    candidates: List[Dict[str, Any]] = []
    for ctx_name, ctx_info in SEMANTIC_CONTEXTS.items():
        score = score_context_alias_match(q, ctx_info.get("aliases", []))
        if score > 0:
            candidates.append({
                "context_name": ctx_name,
                "score": score,
                "lexical_score": score,
                "embedding_score": 0.0,
                "status": ctx_info.get("status"),
                "table": ctx_info.get("table"),
                "classifiers": list(ctx_info.get("classifiers", [])),
                "classifier_priority": ctx_info.get("classifier_priority", 0.0),
                "classifier_explanations": ctx_info.get("classifier_explanations", []),
            })
    candidates.sort(key=lambda x: (x["score"], x.get("classifier_priority", 0.0)), reverse=True)
    return candidates


def compute_metric_decision_score(metric_candidate: Dict[str, Any]) -> float:
    lexical = metric_candidate.get("lexical_score", metric_candidate.get("score", 0.0))
    embedding = metric_candidate.get("embedding_score", 0.0)
    classifier_priority = metric_candidate.get("classifier_priority", 0.0)
    if get_retrieval_mode() == "embedding_only":
        w_lex, w_emb, w_cls = get_dynamic_embedding_weights(embedding)
    else:
        w_lex, w_emb, w_cls = get_dynamic_metric_weights(lexical)
    return round(_clamp_score(w_lex * lexical + w_emb * embedding + w_cls * classifier_priority), 4)


def choose_best_metric_with_classifiers(metric_candidates: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not metric_candidates:
        return None
    enriched = []
    for candidate in metric_candidates:
        item = dict(candidate)
        item["decision_score"] = compute_metric_decision_score(item)
        enriched.append(item)
    enriched.sort(key=lambda x: (x.get("score", 0.0), x.get("decision_score", 0.0), x.get("classifier_priority", 0.0)), reverse=True)
    return enriched[0]


def choose_contexts_with_classifiers(selected_metric: Optional[str], context_candidates: List[Dict[str, Any]], fallback_requirement: Optional[str] = None) -> List[str]:
    allowed = set(get_available_contexts_for_metric(selected_metric)) if selected_metric else None
    ranked = sorted(context_candidates, key=lambda x: (x.get("lexical_score", 0.0), x.get("score", 0.0), x.get("classifier_priority", 0.0)), reverse=True)
    selected = []
    for cand in ranked:
        ctx = cand["context_name"]
        if allowed is not None and ctx not in allowed:
            continue
        selected.append(ctx)
    return list(dict.fromkeys(selected))


def _add_priority_node(nodes: List[Dict[str, Any]], node: str, node_type: str, classifiers: List[str], priority: float) -> None:
    nodes.append({
        "node": node,
        "node_type": node_type,
        "classifiers": list(classifiers or []),
        "classifier_priority": _clamp_score(priority),
        "priority_score": _clamp_score(priority),
        "classifier_explanations": explain_classifiers(classifiers),
    })


def build_subgraph_from_signals(metric_name: str, contexts: Optional[List[str]] = None, question: Optional[str] = None, prefer_trip_time: str = "start") -> Dict[str, Any]:
    metric = get_metric(metric_name)
    if not metric:
        return {"metric_name": metric_name, "tables": [], "joins": [], "group_by_fields": [], "select_fields": [], "where_clauses": [], "warnings": [f"Métrica desconhecida: {metric_name}"]}

    contexts = contexts or []
    question = question or ""
    base_table = metric["base_table"]
    allowed_contexts = set(metric.get("allowed_contexts", []))
    tables = set(metric.get("required_tables", []))
    joins: List[str] = []
    group_by_fields: List[str] = []
    select_fields: List[Dict[str, str]] = [{"alias": metric_name, "sql": build_metric_expression(metric_name, metric, question)}]
    where_clauses: List[str] = []
    warnings: List[str] = []
    ranking = infer_ranking(question, metric_name)
    time_filter = infer_time_filter(question)
    time_grouping = infer_time_grouping(question)

    if metric.get("metric_filter_sql"):
        where_clauses.append(metric["metric_filter_sql"])
    if "dim_metric" in (metric.get("required_tables", []) or []):
        metric_join = BASE_TABLE_CONTEXT_JOINS.get(base_table, {}).get("__metric_dimension__")
        if metric_join:
            joins.append(metric_join)

    valid_contexts: List[str] = []
    for ctx in list(dict.fromkeys(contexts)):
        if ctx not in allowed_contexts:
            continue
        status = get_context_status(ctx)
        if status == "missing":
            warnings.append(f"O contexto '{ctx}' está indisponível no DW.")
            continue
        if status == "limited":
            warnings.append(f"O contexto '{ctx}' está limitado no DW.")
        valid_contexts.append(ctx)

    for ctx in valid_contexts:
        ctx_meta = SEMANTIC_CONTEXTS.get(ctx, {})
        ctx_table = ctx_meta.get("table")
        if ctx_table:
            tables.add(ctx_table)
        join_sql = BASE_TABLE_CONTEXT_JOINS.get(base_table, {}).get(ctx)
        if join_sql and join_sql not in joins:
            joins.append(join_sql)
        granularity = (time_grouping or infer_time_granularity(question)) if ctx == "time" else "default"
        field_sql = get_context_group_field_for_base_table(ctx, base_table, granularity)
        if field_sql:
            group_by_fields.append(field_sql)
            select_fields.append({"alias": f"time_{granularity}" if ctx == "time" else ctx, "sql": field_sql})

    if time_filter:
        if "time" not in valid_contexts:
            valid_contexts.append("time")
        time_field_sql = detect_time_column(base_table)
        if time_field_sql:
            where_clauses.append(time_filter_to_sql(time_filter, time_field_sql))
        else:
            warnings.append(f"Não foi possível inferir coluna temporal principal para {base_table}.")

    priority_nodes: List[Dict[str, Any]] = []
    _add_priority_node(priority_nodes, metric_name, "metric", metric.get("classifiers", []), metric.get("classifier_priority", 0.0))
    for ctx in valid_contexts:
        info = SEMANTIC_CONTEXTS.get(ctx, {})
        _add_priority_node(priority_nodes, ctx, "context", info.get("classifiers", []), info.get("classifier_priority", 0.0))
    for table in sorted(tables):
        info = DW_OBJECTS.get(table, {})
        _add_priority_node(priority_nodes, table, "dw_object", info.get("classifiers", []), info.get("classifier_priority", 0.0))
    priority_nodes.sort(key=lambda x: x.get("classifier_priority", 0.0), reverse=True)

    return {
        "metric_name": metric_name,
        "base_table": base_table,
        "from_clause": f"FROM {DEFAULT_SCHEMA}.{base_table}",
        "metric_expression": select_fields[0]["sql"],
        "metric_filter_sql": metric.get("metric_filter_sql"),
        "resolved_aggregation": resolve_metric_aggregation(question, metric),
        "tables": sorted(tables),
        "joins": list(dict.fromkeys(joins)),
        "group_by_fields": list(dict.fromkeys(group_by_fields)),
        "select_fields": select_fields,
        "where_clauses": list(dict.fromkeys(where_clauses)),
        "valid_contexts": valid_contexts,
        "warnings": list(dict.fromkeys(warnings)),
        "time_filter": time_filter,
        "ranking": ranking,
        "priority_nodes": priority_nodes,
    }


def build_semantic_signal_package(question: str, top_k_metrics: int = 5) -> Dict[str, Any]:
    metric_candidates = find_metric_candidates(question, top_k_metrics)
    context_candidates = find_context_candidates(question)
    best = choose_best_metric_with_classifiers(metric_candidates)
    selected_metric = best["metric_name"] if best else None
    selected_contexts = choose_contexts_with_classifiers(selected_metric, context_candidates)
    subgraph = build_subgraph_from_signals(selected_metric, selected_contexts, question) if selected_metric else None
    return {"question": question, "question_normalized": normalize_text(question), "selected_metric": selected_metric, "selected_contexts": selected_contexts, "metric_candidates": metric_candidates, "context_candidates": context_candidates, "best_metric_candidate": best, "subgraph": subgraph}


def render_subgraph_as_text(subgraph: Dict[str, Any]) -> str:
    if not subgraph:
        return "Subgrafo vazio."
    lines: List[str] = []
    for label, key in [("Métrica", "metric_name"), ("Tabela base", "base_table"), ("Expressão resolvida da métrica", "metric_expression"), ("Agregação resolvida", "resolved_aggregation")]:
        if subgraph.get(key):
            lines.append(f"{label}: {subgraph[key]}")
    if subgraph.get("ranking"):
        r = subgraph["ranking"]
        lines.append(f"Ranking: ORDER BY {r.get('order_by_alias')} {r.get('direction')} LIMIT {r.get('limit')}")
    if subgraph.get("tables"):
        lines.append(f"Tabelas autorizadas: {', '.join(subgraph['tables'])}")
    if subgraph.get("joins"):
        lines.append("Joins autorizados:")
        lines.extend(f"  - {j}" for j in subgraph["joins"])
    if subgraph.get("select_fields"):
        lines.append("Campos sugeridos para SELECT:")
        lines.extend(f"  - {f['alias']}: {f['sql']}" for f in subgraph["select_fields"])
    if subgraph.get("group_by_fields"):
        lines.append("Campos permitidos para GROUP BY:")
        lines.extend(f"  - {f}" for f in subgraph["group_by_fields"])
    if subgraph.get("where_clauses"):
        lines.append("Cláusulas WHERE obrigatórias:")
        lines.extend(f"  - {c}" for c in subgraph["where_clauses"])
    if subgraph.get("priority_nodes"):
        lines.append("Classificadores dos nós relevantes:")
        for node in subgraph["priority_nodes"]:
            cls = ", ".join(node.get("classifiers", [])) or "nenhum"
            lines.append(f"  - {node.get('node')} ({node.get('node_type')}) | classifiers=[{cls}] | priority={node.get('classifier_priority', 0.0)}")
    if subgraph.get("warnings"):
        lines.append("Avisos:")
        lines.extend(f"  - {w}" for w in subgraph["warnings"])
    return "\n".join(lines)


# Inicialização sem BD para permitir imports isolados. No core, deve ser chamada
# novamente com db.get_metadata() antes de construir/carregar o grafo principal.
initialise_semantic_model_from_metadata({}, schema=DEFAULT_SCHEMA)
