import json
import logging
import time

from db_executor import DBExecutor
from graph_retriever import build_baseline_package, load_graph
from llm_client import LLMClient
from prompt_builder import build_prompt
from evaluation_recorder import build_evaluation_record, append_evaluation_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)

pipeline_logger = logging.getLogger("pipeline")

SCENARIO_NAME = "C1"


def print_semantic_summary(question: str, baseline_package: dict) -> None:
    selected_metric = baseline_package.get("selected_metric") or "nenhuma"
    selected_contexts = baseline_package.get("selected_contexts", [])

    print(f"Pergunta: {question}\n")
    print("Interpretação semântica:")
    print(f"- Métrica principal: {selected_metric}")
    print(
        f"- Contextos selecionados: {', '.join(selected_contexts) if selected_contexts else 'nenhum'}"
    )


def _collect_prompt_token_metrics(llm: LLMClient, question: str, prompt_debug: dict) -> dict:
    token_counts = {
        "question_tokens": llm.estimate_tokens(question),
        "context_tokens": llm.estimate_tokens(prompt_debug.get("context_block", "")),
        "user_prompt_tokens": llm.estimate_tokens(prompt_debug.get("full_prompt", "")),
        "system_prompt_tokens": llm.estimate_tokens(llm.system_prompt),
        "prompt_total_tokens": llm.estimate_tokens(
            llm.system_prompt + "\n" + prompt_debug.get("full_prompt", "")
        ),
        "tables_count": prompt_debug.get("tables_count", 0),
        "joins_count": prompt_debug.get("joins_count", 0),
        "select_fields_count": prompt_debug.get("select_fields_count", 0),

        # Estes campos são preenchidos depois da chamada ao Ollama.
        "ollama_prompt_eval_count": None,
        "ollama_eval_count": None,
        "generated_sql_tokens": None,
    }

    return token_counts


def _log_prompt_token_metrics(llm: LLMClient, question: str, prompt_debug: dict) -> dict:
    token_counts = _collect_prompt_token_metrics(llm, question, prompt_debug)

    llm.logger.info("TOKEN_METRICS — pergunta_tokens=%s", token_counts["question_tokens"])
    llm.logger.info("TOKEN_METRICS — contexto_tokens=%s", token_counts["context_tokens"])
    llm.logger.info("TOKEN_METRICS — user_prompt_tokens=%s", token_counts["user_prompt_tokens"])
    llm.logger.info(
        "TOKEN_METRICS — tabelas_enviadas=%s | joins_enviados=%s | select_fields_enviados=%s",
        token_counts["tables_count"],
        token_counts["joins_count"],
        token_counts["select_fields_count"],
    )
    llm.logger.info("TOKEN_METRICS — system_prompt_tokens=%s", token_counts["system_prompt_tokens"])
    llm.logger.info("TOKEN_METRICS — prompt_total_tokens=%s", token_counts["prompt_total_tokens"])

    return token_counts


def _ms_since(start: float) -> int:
    return int(round((time.perf_counter() - start) * 1000))


def main():
    graph = load_graph()
    llm = LLMClient(model="qwen2.5:7b")
    db = DBExecutor()

    while True:
        question = input("\nPergunta (ENTER para sair): ").strip()

        if not question:
            break

        total_start = time.perf_counter()
        timings_ms = {}

        pipeline_logger.info("Pergunta recebida: %s", question)

        step_start = time.perf_counter()
        baseline_package = build_baseline_package(graph, question)
        timings_ms["retrieval_ms"] = _ms_since(step_start)

        selected_metric = baseline_package.get("selected_metric")
        signal_subgraph = baseline_package.get("signal_subgraph")

        if not selected_metric or not signal_subgraph:
            print("\nNão foi possível identificar uma métrica principal com confiança.")
            print("Tenta reformular a pergunta usando termos do domínio analítico.")
            continue

        print_semantic_summary(question, baseline_package)

        step_start = time.perf_counter()
        prompt_text, prompt_debug = build_prompt(
            user_question=question,
            baseline_package=baseline_package,
            db=db,
            return_debug=True,
        )
        timings_ms["prompt_build_ms"] = _ms_since(step_start)

        token_counts = _log_prompt_token_metrics(llm, question, prompt_debug)

        try:
            # Cenário 1 básico:
            # O grafo limita o espaço de tabelas, joins e campos enviados.
            # A composição SQL final fica a cargo do LLM.
            step_start = time.perf_counter()
            sql_final = llm.generate_sql(prompt_text)
            timings_ms["llm_generation_ms"] = _ms_since(step_start)

            # Métricas reais devolvidas pelo Ollama, caso estejam disponíveis no llm_client.py.
            ollama_metrics = getattr(llm, "last_ollama_metrics", {}) or {}

            token_counts["ollama_prompt_eval_count"] = ollama_metrics.get(
                "ollama_prompt_eval_count"
            )
            token_counts["ollama_eval_count"] = ollama_metrics.get(
                "ollama_eval_count"
            )

            # Mantém também a estimativa antiga para histórico/debug,
            # embora o novo CSV use context_tokens e ollama_prompt_eval_count.
            token_counts["generated_sql_tokens"] = llm.estimate_tokens(sql_final)

            llm.logger.info(
                "TOKEN_METRICS — ollama_prompt_eval_count=%s",
                token_counts["ollama_prompt_eval_count"],
            )
            llm.logger.info(
                "TOKEN_METRICS — ollama_eval_count=%s",
                token_counts["ollama_eval_count"],
            )
            llm.logger.info(
                "TOKEN_METRICS — generated_sql_tokens=%s",
                token_counts["generated_sql_tokens"],
            )

            print("\n=== SQL FINAL ===")
            print(sql_final)

        except Exception as exc:
            timings_ms["total_ms"] = _ms_since(total_start)
            print(f"\nErro LLM: {exc}")
            continue

        step_start = time.perf_counter()
        result = db.execute_rag_query(sql_final)
        timings_ms["db_execution_ms"] = _ms_since(step_start)
        timings_ms["total_ms"] = _ms_since(total_start)

        print("\n" + "=" * 100)

        if result["success"]:
            print(f"{result['row_count']} linhas reais:")

            for row in result["data"]:
                print(json.dumps(row, indent=2, ensure_ascii=False, default=str))
        else:
            print(f"ERRO BD: {result['error']}")
            print("\nSQL executada:")
            print(sql_final)

        # Guarda evidência para avaliação posterior com LLM-as-a-judge.
        record = build_evaluation_record(
            scenario=SCENARIO_NAME,
            question=question,
            baseline_package=baseline_package,
            prompt_debug=prompt_debug,
            generated_sql=sql_final,
            execution_result=result,
            model_name=llm.model,
            token_counts=token_counts,
            timings_ms=timings_ms,
        )

        eval_path = append_evaluation_record(record)
        pipeline_logger.info("Registo de avaliação guardado em: %s", eval_path)


if __name__ == "__main__":
    main()
