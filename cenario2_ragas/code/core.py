import json
import logging
import os
import re
import time

from graph_retriever import load_graph, build_semantic_graph_package
from prompt_builder import build_prompt
from llm_client import LLMClient
from db_executor import DBExecutor
from semantic_model import render_subgraph_as_text
from evaluation_recorder import build_evaluation_record, append_evaluation_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")

SCENARIO_NAME = "C2"

AGGREGATE_FUNCTIONS = ("SUM(", "AVG(", "COUNT(", "MIN(", "MAX(")


def _ms_since(start: float) -> int:
    return int(round((time.perf_counter() - start) * 1000))


def _compute_retrieval_security_score(signal_subgraph: dict) -> float:
    signal_subgraph = signal_subgraph or {}
    score = 1.0

    if not signal_subgraph:
        score -= 0.30
    if not signal_subgraph.get("metric_name"):
        score -= 0.25
    if not signal_subgraph.get("base_table"):
        score -= 0.20
    if len(signal_subgraph.get("tables", [])) > 6:
        score -= 0.10
    if signal_subgraph.get("warnings"):
        score -= 0.05

    return round(max(score, 0.0), 3)


def _build_prompt_debug(prompt_text: str, context_text: str, signal_subgraph: dict) -> dict:
    return {
        "question_block": "",
        "context_block": context_text,
        "instruction_block": "",
        "closing_block": "",
        "full_prompt": prompt_text,
        "tables_count": len(signal_subgraph.get("tables", [])),
        "joins_count": len(signal_subgraph.get("joins", [])),
        "select_fields_count": len(signal_subgraph.get("select_fields", [])),
    }


def _collect_token_counts(
    llm: LLMClient,
    question: str,
    prompt_text: str,
    context_text: str,
    signal_subgraph: dict,
) -> dict:
    return {
        "question_tokens": llm.estimate_tokens(question),
        "context_tokens": llm.estimate_tokens(context_text),
        "user_prompt_tokens": llm.estimate_tokens(prompt_text),
        "system_prompt_tokens": llm.estimate_tokens(llm.system_prompt),
        "prompt_total_tokens": llm.estimate_tokens(llm.system_prompt + "\n" + prompt_text),
        "tables_count": len(signal_subgraph.get("tables", [])),
        "joins_count": len(signal_subgraph.get("joins", [])),
        "select_fields_count": len(signal_subgraph.get("select_fields", [])),
        "ollama_prompt_eval_count": None,
        "ollama_eval_count": None,
        "generated_sql_tokens": None,
    }


def print_separator():
    logger.info("\n" + "=" * 100)


def _print_metric_scenarios(graph_package: dict):
    scenarios = graph_package.get("metric_scenarios", [])
    if not scenarios:
        return
    logger.info("\nCenários semânticos candidatos:")
    for idx, scenario in enumerate(scenarios, start=1):
        subgraph = scenario.get("signal_subgraph") or {}
        candidate = scenario.get("candidate") or {}
        logger.info(
            "- [%s] métrica=%s | score=%.3f | path_score=%.3f | agg=%s | base_table=%s | contextos=%s",
            idx,
            scenario.get("metric_name"),
            candidate.get("score", 0.0),
            candidate.get("graph_path_score", 0.0),
            subgraph.get("resolved_aggregation"),
            subgraph.get("base_table"),
            scenario.get("selected_contexts", []),
        )


def print_user_friendly_output(question: str, graph_package: dict):
    signal_subgraph = graph_package.get("signal_subgraph") or {}
    metric_candidates = graph_package.get("metric_candidates", [])
    context_candidates = graph_package.get("context_candidates", [])
    best_metric_candidate = graph_package.get("best_metric_candidate")

    print_separator()
    logger.info("Pergunta: %s\n", question)
    logger.info("Interpretação semântica:")
    logger.info("- Métrica principal: %s", graph_package.get("selected_metric") or "nenhuma")
    logger.info("- Contextos selecionados: %s", ", ".join(graph_package.get("selected_contexts", [])) or "nenhum")

    if best_metric_candidate:
        logger.info("\nDecisão final da métrica:")
        logger.info("- Métrica escolhida: %s", best_metric_candidate["metric_name"])
        logger.info("- Score final: %s", best_metric_candidate.get("score"))
        logger.info("- Score lexical: %s", best_metric_candidate.get("lexical_score"))
        logger.info("- Score embedding: %s", best_metric_candidate.get("embedding_score"))
        logger.info("- Score caminho/grafo: %s", best_metric_candidate.get("graph_path_score"))
        logger.info("- Classificadores da métrica: %s", list(best_metric_candidate.get("classifiers", [])))
        logger.info("- Prioridade da métrica: %s", best_metric_candidate.get("classifier_priority"))
        logger.info("- Pesos usados: %s", best_metric_candidate.get("classifier_weights"))
        if best_metric_candidate.get("graph_path_details"):
            logger.info("- Detalhe do caminho classificado: %s", best_metric_candidate.get("graph_path_details"))

    if metric_candidates:
        logger.info("\nTop métricas/caminhos candidatos:")
        for c in metric_candidates:
            logger.info(
                "- %s (score=%.3f, retrieval=%s, path=%s, base_table=%s, lexical=%s, embedding=%s, classifiers=%s)",
                c["metric_name"],
                c.get("score", 0.0),
                c.get("retrieval_score"),
                c.get("graph_path_score"),
                c.get("base_table"),
                c.get("lexical_score"),
                c.get("embedding_score"),
                list(c.get("classifiers", [])),
            )

    if context_candidates:
        logger.info("\nTop contextos candidatos:")
        for c in context_candidates:
            logger.info(
                "- %s (score=%.3f, status=%s, table=%s, classifiers=%s, classifier_priority=%s)",
                c["context_name"],
                c.get("score", 0.0),
                c.get("status"),
                c.get("table"),
                list(c.get("classifiers", [])),
                c.get("classifier_priority"),
            )

    _print_metric_scenarios(graph_package)

    if signal_subgraph:
        logger.info("\nSubgrafo semântico principal:\n%s", render_subgraph_as_text(signal_subgraph))
        if signal_subgraph.get("graph_path_details"):
            logger.info("\nScore do caminho no grafo principal: %s", signal_subgraph.get("graph_path_score"))

    warnings = graph_package.get("signal_warnings", [])
    if warnings:
        logger.info("\nAvisos:")
        for warning in warnings:
            logger.info("- %s", warning)


def validate_graph_package(graph_package: dict) -> tuple[bool, str]:
    if not graph_package.get("selected_metric") or not graph_package.get("signal_subgraph"):
        return False, "Não foi possível identificar uma métrica principal com confiança."
    return True, ""


def has_aggregations(select_fields: list[dict]) -> bool:
    for field in select_fields:
        sql = (field.get("sql") or "").upper()
        if any(func in sql for func in AGGREGATE_FUNCTIONS):
            return True
    return False


def build_sql_from_subgraph(signal_subgraph: dict) -> str:
    select_clause = ",\n       ".join(
        f"{field['sql']} AS {field['alias']}"
        for field in signal_subgraph.get("select_fields", [])
    )
    from_clause = signal_subgraph.get("from_clause") or f"FROM analytics.{signal_subgraph.get('base_table')}"
    joins = "\n".join(signal_subgraph.get("joins", []))
    where_clauses = signal_subgraph.get("where_clauses", [])
    group_by_fields = signal_subgraph.get("group_by_fields", [])
    ranking = signal_subgraph.get("ranking") or {}

    parts = [f"SELECT {select_clause}", from_clause]
    if joins:
        parts.append(joins)
    if where_clauses:
        parts.append("WHERE " + "\n  AND ".join(where_clauses))
    if group_by_fields and has_aggregations(signal_subgraph.get("select_fields", [])):
        parts.append("GROUP BY " + ", ".join(group_by_fields))
    if ranking:
        order_alias = ranking.get("order_by_alias")
        direction = ranking.get("direction", "DESC")
        limit = int(ranking.get("limit", 1))
        if order_alias:
            parts.append(f"ORDER BY {order_alias} {direction}")
            parts.append(f"LIMIT {limit}")

    return "\n".join([p for p in parts if p]) + ";"


def _extract_select_and_rest(sql: str):
    m = re.match(r"\s*SELECT\s+(.*?)\s+FROM\s+(.*)$", sql.strip().rstrip(";"), flags=re.IGNORECASE | re.DOTALL)
    if not m:
        return None, None
    return m.group(1).strip(), "FROM " + m.group(2).strip()


def enforce_sql_structure(sql: str, signal_subgraph: dict) -> str:
    if not sql:
        return build_sql_from_subgraph(signal_subgraph)

    select_fields = signal_subgraph.get("select_fields", [])
    group_by_fields = signal_subgraph.get("group_by_fields", [])
    joins = signal_subgraph.get("joins", [])
    where_clauses = signal_subgraph.get("where_clauses", [])
    base_table = signal_subgraph.get("base_table")
    ranking = signal_subgraph.get("ranking") or {}

    sql_upper = sql.upper()
    select_clause, _rest = _extract_select_and_rest(sql)
    if not select_clause:
        return build_sql_from_subgraph(signal_subgraph)

    if base_table and f"ANALYTICS.{base_table}".upper() not in sql_upper:
        return build_sql_from_subgraph(signal_subgraph)

    select_clause_upper = select_clause.upper()
    for field in select_fields:
        field_sql = (field.get("sql") or "").upper()
        field_alias = (field.get("alias") or "").upper()
        if field_sql and field_sql not in select_clause_upper:
            return build_sql_from_subgraph(signal_subgraph)
        if field_alias and f"AS {field_alias}" not in select_clause_upper:
            return build_sql_from_subgraph(signal_subgraph)

    for join_sql in joins:
        if join_sql and join_sql.upper() not in sql_upper:
            return build_sql_from_subgraph(signal_subgraph)

    for clause in where_clauses:
        if clause and clause.upper() not in sql_upper:
            return build_sql_from_subgraph(signal_subgraph)

    needs_group_by = bool(group_by_fields) and has_aggregations(select_fields)
    if needs_group_by:
        if "GROUP BY" not in sql_upper:
            return build_sql_from_subgraph(signal_subgraph)
        for field in group_by_fields:
            if field.upper() not in sql_upper:
                return build_sql_from_subgraph(signal_subgraph)

    if ranking:
        order_alias = str(ranking.get("order_by_alias", "")).upper()
        direction = str(ranking.get("direction", "DESC")).upper()
        limit = str(ranking.get("limit", 1))
        if "ORDER BY" not in sql_upper or order_alias not in sql_upper or direction not in sql_upper or f"LIMIT {limit}" not in sql_upper:
            return build_sql_from_subgraph(signal_subgraph)

    return sql.rstrip().rstrip(";") + ";"


def generate_sql_from_question(question: str, graph, llm: LLMClient, db: DBExecutor) -> tuple[str | None, dict | None]:
    logger.info("Pergunta recebida: %s", question)
    graph_package = build_semantic_graph_package(G=graph, question=question)
    is_valid, error_message = validate_graph_package(graph_package)
    if not is_valid:
        logger.info("\n%s", error_message)
        logger.info("Tenta reformular a pergunta usando termos do domínio analítico.")
        return None, None

    print_user_friendly_output(question=question, graph_package=graph_package)

    prompt_text = build_prompt(user_question=question, graph_package=graph_package, db=db)
    signal_subgraph = graph_package.get("signal_subgraph") or {}
    context_text = render_subgraph_as_text(signal_subgraph)
    control_metrics = {
        "tabelas_enviadas": len(signal_subgraph.get("tables", [])),
        "joins_enviados": len(signal_subgraph.get("joins", [])),
        "select_fields_enviados": len(signal_subgraph.get("select_fields", [])),
        "contextos_enviados": len(signal_subgraph.get("valid_contexts", [])),
        "metricas_candidatas": len(graph_package.get("metric_candidates", [])),
        "contextos_candidatos": len(graph_package.get("context_candidates", [])),
    }

    try:
        sql_final = llm.generate_sql(
            prompt_text,
            question=question,
            context_text=context_text,
            control_metrics=control_metrics,
        )
        sql_final = enforce_sql_structure(sql_final, signal_subgraph)
    except TypeError:
        sql_final = llm.generate_sql(prompt_text)
        sql_final = enforce_sql_structure(sql_final, signal_subgraph)
    except Exception as e:
        logger.info("\nErro LLM: %s", e)
        return None, graph_package

    logger.info("\n=== SQL FINAL ===")
    logger.info(sql_final)
    return sql_final, graph_package


def execute_and_print_results(db: DBExecutor, sql_final: str):
    print_separator()
    result = db.execute_rag_query(sql_final)

    if result["success"]:
        logger.info("%s linhas reais:", result["row_count"])
        for row in result["data"]:
            logger.info(json.dumps(row, indent=2, ensure_ascii=False, default=str))
    else:
        logger.info("ERRO BD: %s", result["error"])
        logger.info("\nSQL executada:")
        logger.info(sql_final)

    return result


def _load_model_settings() -> dict:
    path = os.path.join(os.path.dirname(__file__), "config", "model_settings.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}


def main():
    settings = _load_model_settings()
    model_name = settings.get("llm_model", "qwen2.5:7b")
    max_tokens = int(settings.get("max_tokens", 500))

    llm = LLMClient(model=model_name, max_tokens=max_tokens)
    db = DBExecutor()

    graph = load_graph(db_metadata=db.get_metadata(), schema=db.schema)
    logger.info(
        "Grafo principal carregado: %s nós, %s relações",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )

    while True:
        question = input("\nPergunta (ENTER para sair): ").strip()

        if not question:
            break

        total_start = time.perf_counter()
        timings_ms = {}

        logger.info("Pergunta recebida: %s", question)

        step_start = time.perf_counter()
        graph_package = build_semantic_graph_package(G=graph, question=question)
        timings_ms["retrieval_ms"] = _ms_since(step_start)

        is_valid, error_message = validate_graph_package(graph_package)

        if not is_valid:
            timings_ms["total_ms"] = _ms_since(total_start)
            logger.info("\n%s", error_message)
            logger.info("Tenta reformular a pergunta usando termos do domínio analítico.")
            continue

        print_user_friendly_output(question=question, graph_package=graph_package)

        signal_subgraph = graph_package.get("signal_subgraph") or {}
        graph_package["retrieval_security_score"] = _compute_retrieval_security_score(signal_subgraph)

        step_start = time.perf_counter()
        prompt_text = build_prompt(
            user_question=question,
            graph_package=graph_package,
            db=db,
        )
        context_text = render_subgraph_as_text(signal_subgraph)
        prompt_debug = _build_prompt_debug(prompt_text, context_text, signal_subgraph)
        timings_ms["prompt_build_ms"] = _ms_since(step_start)

        control_metrics = {
            "tabelas_enviadas": len(signal_subgraph.get("tables", [])),
            "joins_enviados": len(signal_subgraph.get("joins", [])),
            "select_fields_enviados": len(signal_subgraph.get("select_fields", [])),
            "contextos_enviados": len(signal_subgraph.get("valid_contexts", [])),
            "metricas_candidatas": len(graph_package.get("metric_candidates", [])),
            "contextos_candidatos": len(graph_package.get("context_candidates", [])),
        }

        token_counts = _collect_token_counts(
            llm=llm,
            question=question,
            prompt_text=prompt_text,
            context_text=context_text,
            signal_subgraph=signal_subgraph,
        )

        try:
            step_start = time.perf_counter()
            sql_final = llm.generate_sql(
                prompt_text,
                question=question,
                context_text=context_text,
                control_metrics=control_metrics,
            )
            sql_final = enforce_sql_structure(sql_final, signal_subgraph)
            timings_ms["llm_generation_ms"] = _ms_since(step_start)

            ollama_metrics = getattr(llm, "last_ollama_metrics", {}) or {}
            token_counts["ollama_prompt_eval_count"] = ollama_metrics.get("ollama_prompt_eval_count")
            token_counts["ollama_eval_count"] = ollama_metrics.get("ollama_eval_count")
            token_counts["generated_sql_tokens"] = llm.estimate_tokens(sql_final)

            logger.info("\n=== SQL FINAL ===")
            logger.info(sql_final)

        except Exception as exc:
            timings_ms["total_ms"] = _ms_since(total_start)
            logger.info("\nErro LLM: %s", exc)
            continue

        step_start = time.perf_counter()
        result = execute_and_print_results(db=db, sql_final=sql_final)
        timings_ms["db_execution_ms"] = _ms_since(step_start)
        timings_ms["total_ms"] = _ms_since(total_start)

        record = build_evaluation_record(
            scenario=SCENARIO_NAME,
            question=question,
            baseline_package=graph_package,
            prompt_debug=prompt_debug,
            generated_sql=sql_final,
            execution_result=result,
            model_name=llm.model,
            token_counts=token_counts,
            timings_ms=timings_ms,
        )

        eval_path = append_evaluation_record(record)
        logger.info("Registo de avaliação guardado em: %s", eval_path)


if __name__ == "__main__":
    main()
