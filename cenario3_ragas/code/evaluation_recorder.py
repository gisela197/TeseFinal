"""
evaluation_recorder.py — Registo de evidência para avaliação RAGAS do Cenário 3.

O Cenário 3 não gera SQL. Guarda, por pergunta:
- pergunta;
- chunks recuperados;
- scores de retrieval;
- resposta final do LLM;
- tempos;
- tokens;
- metadados úteis para comparação com C1/C2.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_EVAL_LOG_PATH = os.environ.get(
    "CENARIO3_EVAL_LOG_PATH",
    os.path.join(os.path.dirname(__file__), "data", "ragas_eval_records.jsonl"),
)


def _json_default(value: Any) -> str:
    if isinstance(value, Decimal):
        return str(value)
    return str(value)


def _compact_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_json_default)


def _raw_json_safe(raw: Any) -> Any:
    try:
        json.dumps(raw, ensure_ascii=False, default=_json_default)
        return raw
    except Exception:
        return str(raw)


def build_retrieved_contexts(retrieval, max_chunks: int = 15) -> List[str]:
    contexts: List[str] = []

    for idx, (chunk, score) in enumerate(zip(retrieval.chunks, retrieval.scores), start=1):
        if idx > max_chunks:
            break

        contexts.append(
            f"Chunk {idx}\n"
            f"chunk_id: {chunk.chunk_id}\n"
            f"label: {chunk.label}\n"
            f"table: {chunk.table}\n"
            f"score: {score:.6f}\n"
            f"texto:\n{chunk.text}"
        )

    return contexts


def build_chunk_metadata(retrieval, max_chunks: int = 15) -> List[Dict[str, Any]]:
    metadata: List[Dict[str, Any]] = []

    for idx, (chunk, score) in enumerate(zip(retrieval.chunks, retrieval.scores), start=1):
        if idx > max_chunks:
            break

        raw = chunk.raw or {}
        metadata.append(
            {
                "rank": idx,
                "chunk_id": chunk.chunk_id,
                "label": chunk.label,
                "table": chunk.table,
                "score": float(score),
                "summary_type": raw.get("summary_type"),
                "source_table": raw.get("source_table"),
                "entity_column": raw.get("entity_column"),
                "entity_value": raw.get("entity_value"),
                "metric_column": raw.get("metric_column"),
                "aggregation": raw.get("aggregation"),
                "month": raw.get("month"),
                "year": raw.get("year"),
                "raw": _raw_json_safe(raw),
            }
        )

    return metadata


def build_evaluation_record(
    *,
    scenario: str,
    question: str,
    retrieval,
    response,
    model_name: str,
    token_counts: Dict[str, Any] | None = None,
    timings_ms: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    top_score = float(retrieval.scores[0]) if retrieval.scores else 0.0
    selected_contexts = [chunk.chunk_id for chunk in retrieval.chunks]

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scenario": scenario,
        "generator_model": model_name,
        "user_input": question,
        "retrieved_contexts": build_retrieved_contexts(retrieval),
        "retrieved_chunks": build_chunk_metadata(retrieval),
        "response": response.answer if hasattr(response, "answer") else str(response),
        "selected_metric": "vectorial_retrieval",
        "selected_contexts": selected_contexts,
        "retrieval_security_score": top_score,
        "top_retrieval_score": top_score,
        "n_chunks_used": len(retrieval.chunks),
        "generated_sql": None,
        "sql_execution_success": None,
        "sql_error": None,
        "sql_row_count": None,
        "sql_result": None,
        "allowed_tables": [],
        "allowed_joins": [],
        "allowed_select_fields": [],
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
