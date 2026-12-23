"""Registo de evidência para avaliação RAGAS/LLM-as-a-judge.

Este módulo não avalia durante a execução do cenário. Apenas guarda, por cada
pergunta, os dados necessários para avaliação posterior:
- pergunta;
- contextos/metadados recuperados;
- SQL gerada;
- resultado SQL executado;
- resposta apresentada;
- tempos;
- tokens estimados;
- tabelas autorizadas para detetar data leakage.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_EVAL_LOG_PATH = os.environ.get(
    "CENARIO1_EVAL_LOG_PATH",
    os.path.join(os.path.dirname(__file__), "data", "ragas_eval_records.jsonl"),
)


def _json_default(value: Any) -> str:
    if isinstance(value, Decimal):
        return str(value)
    return str(value)


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def format_sql_result(result: Dict[str, Any], max_rows: int = 50) -> str:
    """Converte o resultado da BD para texto controlado para o juiz."""
    if not result.get("success"):
        return f"ERRO_SQL: {result.get('error')}"

    rows = result.get("data") or []
    visible_rows = rows[:max_rows]
    omitted = max(0, len(rows) - len(visible_rows))

    payload = {
        "row_count": result.get("row_count", len(rows)),
        "rows": visible_rows,
    }
    if omitted:
        payload["nota"] = f"Foram omitidas {omitted} linhas no texto enviado ao juiz."

    return json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default)


def build_final_answer_from_sql_result(result: Dict[str, Any], max_rows: int = 50) -> str:
    """Cria a resposta textual que será avaliada pelo RAGAS.

    O Cenário 1 gera SQL e apresenta linhas. Como não há uma segunda chamada ao
    LLM para transformar o resultado em linguagem natural, a resposta final do
    sistema é registada como a apresentação textual/JSON do resultado.
    """
    if not result.get("success"):
        return f"A consulta SQL falhou com o erro: {result.get('error')}"

    row_count = result.get("row_count", 0)
    return (
        f"A consulta devolveu {row_count} linha(s). Resultado apresentado ao utilizador:\n"
        f"{format_sql_result(result, max_rows=max_rows)}"
    )


def build_retrieved_contexts(baseline_package: Dict[str, Any], prompt_debug: Dict[str, Any]) -> List[str]:
    """Constrói os contextos que serão usados pelo RAGAS.

    Inclui o bloco enviado ao LLM e um resumo das decisões de retrieval/grafo.
    """
    signal_subgraph = baseline_package.get("signal_subgraph") or {}

    retrieval_summary = {
        "selected_metric": baseline_package.get("selected_metric"),
        "selected_contexts": baseline_package.get("selected_contexts", []),
        "retrieval_query": baseline_package.get("retrieval_query"),
        "retrieval_security_score": baseline_package.get("retrieval_security_score"),
        "metric_candidates": baseline_package.get("metric_candidates", []),
        "context_candidates": baseline_package.get("context_candidates", []),
        "signal_warnings": baseline_package.get("signal_warnings", []),
        "signal_subgraph": {
            "metric_name": signal_subgraph.get("metric_name"),
            "base_table": signal_subgraph.get("base_table"),
            "metric_expression": signal_subgraph.get("metric_expression"),
            "tables": signal_subgraph.get("tables", []),
            "joins": signal_subgraph.get("joins", []),
            "select_fields": signal_subgraph.get("select_fields", []),
            "group_by_fields": signal_subgraph.get("group_by_fields", []),
            "where_clauses": signal_subgraph.get("where_clauses", []),
        },
    }

    contexts: List[str] = []
    context_block = prompt_debug.get("context_block")
    if context_block:
        contexts.append("CONTEXTO_ENVIADO_AO_LLM:\n" + context_block)

    contexts.append(
        "RESUMO_RETRIEVAL_E_GRAFO:\n"
        + json.dumps(retrieval_summary, indent=2, ensure_ascii=False, default=_json_default)
    )
    return contexts


def build_evaluation_record(
    *,
    scenario: str,
    question: str,
    baseline_package: Dict[str, Any],
    prompt_debug: Dict[str, Any],
    generated_sql: str,
    execution_result: Dict[str, Any],
    model_name: str,
    token_counts: Dict[str, Any] | None = None,
    timings_ms: Dict[str, Any] | None = None,
    max_result_rows_for_judge: int = 50,
) -> Dict[str, Any]:
    """Cria um registo JSONL pronto para avaliação posterior com RAGAS."""
    signal_subgraph = baseline_package.get("signal_subgraph") or {}
    sql_result_text = format_sql_result(execution_result, max_rows=max_result_rows_for_judge)
    final_answer = build_final_answer_from_sql_result(execution_result, max_rows=max_result_rows_for_judge)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "generator_model": model_name,
        "user_input": question,
        "retrieved_contexts": build_retrieved_contexts(baseline_package, prompt_debug),
        "generated_sql": generated_sql,
        "sql_execution_success": bool(execution_result.get("success")),
        "sql_error": execution_result.get("error"),
        "sql_row_count": execution_result.get("row_count", 0),
        "sql_result": sql_result_text,
        "response": final_answer,
        "selected_metric": baseline_package.get("selected_metric"),
        "selected_contexts": baseline_package.get("selected_contexts", []),
        "retrieval_security_score": baseline_package.get("retrieval_security_score"),
        "allowed_tables": signal_subgraph.get("tables", []),
        "allowed_joins": signal_subgraph.get("joins", []),
        "allowed_select_fields": signal_subgraph.get("select_fields", []),
        "token_counts": token_counts or {},
        "timings_ms": timings_ms or {},
    }


def append_evaluation_record(record: Dict[str, Any], path: str = DEFAULT_EVAL_LOG_PATH) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(_compact_json(record) + "\n")
    return str(target)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
