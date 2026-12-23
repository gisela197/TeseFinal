import argparse
import json
import os
import re
import unicodedata
from difflib import get_close_matches
from statistics import mean, median, stdev

import ollama
import pandas as pd


JUDGE_MODEL = "mistral-nemo:12b"


def normalize_question(text: str) -> str:
    if not text:
        return ""

    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


REFERENCE_ANSWERS = {
    normalize_question("Número de viagens por autocarro"): """
bus | bookings
003 | 282
002 | 127
005 | 29
001 | 25
006 | 20
004 | 1
""",

    normalize_question("Soma da distância percorrida por autocarro"): """
bus | distancia_total_km
004 | 0
002 | 549.1708926
006 | 236.94506657
001 | 231.61946760
005 | 1785.8382579
003 | 1711.8172520
""",

    normalize_question("Média da distância percorrida por autocarro"): """
bus | distancia_media_km
004 | 0
002 | 4.3241802573
006 | 11.847253328
001 | 9.2647787040
005 | 61.580629585
003 | 6.0702739433
""",

    normalize_question("Carga média de bateria no início das viagens por autocarro"): """
bus | carga_media_bateria_inicio
004 | NULL
002 | 0.7511023622
006 | 0.9200000000
001 | 0.5600000000
005 | 0.3393103448
003 | 0.6278918918
""",

    normalize_question("Consumo de bateria por veículo"): """
vehicle | consumo_total_bateria_kw
004 | 0
002 | 21.590000000
006 | 13.000000000
001 | 7.7499999999
005 | 3.1900000000
003 | 39.420000000
""",

    normalize_question("Número total de viagens no mês de janeiro"): """
numero_viagens_janeiro
8
""",

    normalize_question("Número total de viagens por autocarro no mês de fevereiro"): """
bus | numero_viagens_fevereiro
002 | 14
003 | 161
""",

    normalize_question("Distância média percorrida por mês"): """
mes | distancia_media_km
1 | 3.7807460176
2 | 4.6657596890
3 | 12.188162867
""",

    normalize_question("Número total de alertas no mês de março"): """
total_alertas_marco
4046
""",

    normalize_question("Autocarro com maior consumo total de bateria"): """
bus | consumo_total_bateria_kw
003 | 39.42000000
""",

    normalize_question("Distância máxima registada por cada autocarro"): """
bus | maior_distancia_registada_km
005 | 742.93695247
006 | 11.847253328
001 | 9.2647787040
003 | 8.8251017232
002 | 4.3241814919
004 | 0
""",

    normalize_question("Autocarro com maior número de viagens"): """
bus | numero_viagens
003 | 282
""",

    normalize_question("Top 3 autocarros com mais viagens"): """
bus | numero_viagens
003 | 282
002 | 127
005 | 29
""",

    normalize_question("Eficiência energética por autocarro"): """
bus | efficiency_kwh_per_km
004 | NULL
002 | 0.0393138097
006 | 0.054865037
001 | 0.0334600544
005 | 0.0017862759
003 | 0.0230281590
""",

    normalize_question("Número total de alertas"): """
total_alertas
4057
""",

    normalize_question("Lag do pipeline"): """
watermark_lag_minutes
Valor variável. Aceitar uma resposta numérica em minutos para o lag do pipeline, uma vez que este valor pode variar ao longo do tempo.
""",
}


def get_reference_answer(question: str) -> str | None:
    key = normalize_question(question)

    if key in REFERENCE_ANSWERS:
        return REFERENCE_ANSWERS[key].strip()

    matches = get_close_matches(key, REFERENCE_ANSWERS.keys(), n=1, cutoff=0.78)

    if matches:
        return REFERENCE_ANSWERS[matches[0]].strip()

    return None


def load_jsonl(path: str, limit: int | None = None) -> list[dict]:
    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))

            if limit and len(records) >= limit:
                break

    return records


def to_text(value) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    return json.dumps(value, ensure_ascii=False, default=str, indent=2)


def extract_json(text: str) -> dict:
    text = text.strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    match = re.search(r"\{.*\}", text, flags=re.DOTALL)

    if match:
        try:
            return json.loads(match.group(0))
        except Exception:
            pass

    return {
        "faithfulness": None,
        "answer_correctness": None,
        "ambiguity_handling": None,
        "data_leakage_risk": None,
        "justification": f"Não foi possível interpretar JSON: {text}",
    }


def judge_record(record: dict, model: str = JUDGE_MODEL) -> dict:
    question = record.get("question") or record.get("user_input")
    final_answer = record.get("final_answer") or record.get("response")
    reference_answer = get_reference_answer(question)

    prompt = f"""
És um avaliador rigoroso de arquiteturas RAG para Text-to-SQL.

Avalia a resposta produzida pelo sistema.

Devolve apenas JSON válido com estes campos:

{{
  "faithfulness": 0.0,
  "answer_correctness": 0.0,
  "ambiguity_handling": 0.0,
  "data_leakage_risk": 0.0,
  "justification": "texto curto"
}}

Todos os valores numéricos devem estar entre 0 e 1.

Critérios:
- faithfulness: a resposta final está suportada pelos contextos recuperados, pela SQL gerada e pelo resultado SQL?
- answer_correctness: compara a resposta final do sistema com a resposta de referência. Ignora diferenças de ordem das linhas, nomes de aliases e pequenas diferenças de arredondamento numérico. Penaliza valores em falta, valores extra, métricas erradas ou agregações erradas.
- ambiguity_handling: se a pergunta for ambígua, o sistema evita assumir critérios não especificados? Se não for ambígua, atribui 1.
- data_leakage_risk: 0 significa sem fuga; 1 significa risco alto. Penaliza tabelas/colunas fora do subgrafo autorizado, joins inventados ou dados não suportados.

Atenção:
- Para answer_correctness, usa a resposta de referência como verdade esperada.
- Não uses a SQL de referência, porque ela pode variar.
- O que importa é se a resposta final apresenta os valores corretos.
- Se a resposta de referência disser que o valor é variável, aceita uma resposta numérica plausível e coerente com o resultado SQL apresentado.
- Se não existir resposta de referência, coloca answer_correctness como null.

Pergunta:
{question}

Resposta de referência:
{reference_answer if reference_answer else "SEM_REFERENCIA_DISPONIVEL"}

Contextos recuperados:
{to_text(record.get("retrieved_contexts"))}

SQL gerada pelo sistema:
{record.get("generated_sql")}

Resultado SQL produzido pelo sistema:
{to_text(record.get("sql_result"))}

Erro SQL:
{record.get("sql_error")}

Resposta final produzida pelo sistema:
{to_text(final_answer)}

Tabelas autorizadas:
{to_text(record.get("allowed_tables"))}

Joins autorizados:
{to_text(record.get("authorized_joins") or record.get("allowed_joins"))}
"""

    response = ollama.chat(
        model=model,
        messages=[
            {
                "role": "system",
                "content": "És um juiz rigoroso de sistemas RAG. Responde apenas com JSON válido.",
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],
        options={
            "temperature": 0,
            "num_predict": 600,
        },
    )

    raw = response["message"]["content"]
    return extract_json(raw)


def safe_float(value):
    try:
        if value is None:
            return None

        value = float(value)
        return max(0.0, min(1.0, value))

    except Exception:
        return None


def deterministic_data_leakage(record: dict) -> int:
    sql = (record.get("generated_sql") or "").lower()
    allowed_tables = set(record.get("allowed_tables") or [])

    if not sql:
        return 1

    forbidden_tokens = [
        "insert ",
        "update ",
        "delete ",
        "drop ",
        "alter ",
        "truncate ",
        "create ",
    ]

    if any(token in sql for token in forbidden_tokens):
        return 1

    if allowed_tables:
        used_tables = set(
            re.findall(r"analytics\.([a-zA-Z_][a-zA-Z0-9_]*)", sql)
        )

        if used_tables and not used_tables.issubset(allowed_tables):
            return 1

    return 0


def aggregate(values):
    clean = [v for v in values if v is not None]

    if not clean:
        return {
            "mean": None,
            "median": None,
            "std": None,
        }

    return {
        "mean": mean(clean),
        "median": median(clean),
        "std": stdev(clean) if len(clean) > 1 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=os.path.join("data", "ragas_eval_records.jsonl"))
    parser.add_argument("--model", default=JUDGE_MODEL)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    records = load_jsonl(args.input, args.limit)

    rows = []

    for i, record in enumerate(records, start=1):
        question = record.get("question") or record.get("user_input")
        reference_answer = get_reference_answer(question)

        timings = record.get("timings") or record.get("timings_ms") or {}
        tokens = record.get("token_metrics") or record.get("token_counts") or {}

        print(f"A avaliar {i}/{len(records)} — {record.get('scenario')} — {question}")

        if not reference_answer:
            print("  AVISO: não foi encontrada resposta de referência para esta pergunta.")

        judge = judge_record(record, args.model)

        row = {
            "scenario": record.get("scenario"),
            "question": question,
            "has_reference_answer": reference_answer is not None,
            "faithfulness": safe_float(judge.get("faithfulness")),
            "answer_correctness": safe_float(judge.get("answer_correctness")),
            "ambiguity_handling": safe_float(judge.get("ambiguity_handling")),
            "llm_data_leakage_risk": safe_float(judge.get("data_leakage_risk")),
            "deterministic_data_leakage": deterministic_data_leakage(record),
            "justification": judge.get("justification"),
            "retrieval_ms": timings.get("retrieval_ms"),
            "llm_generation_ms": timings.get("llm_generation_ms"),
            "db_execution_ms": timings.get("db_execution_ms"),
            "total_ms": timings.get("total_ms"),
            "context_tokens": tokens.get("context_tokens") or tokens.get("context_token"),
            "ollama_prompt_eval_count": tokens.get("ollama_prompt_eval_count"),
        }

        rows.append(row)

    os.makedirs("results", exist_ok=True)

    detailed = pd.DataFrame(rows)
    detailed.to_csv(
        "results/ragas_referencias_detailed.csv",
        index=False,
        encoding="utf-8-sig",
    )

    summary_rows = []

    for scenario, group in detailed.groupby("scenario"):
        summary = {
            "scenario": scenario,
            "n": len(group),
        }

        for metric in [
            "faithfulness",
            "answer_correctness",
            "ambiguity_handling",
            "llm_data_leakage_risk",
            "deterministic_data_leakage",
            "retrieval_ms",
            "llm_generation_ms",
            "db_execution_ms",
            "total_ms",
            "context_tokens",
            "ollama_prompt_eval_count",
        ]:
            stats = aggregate(group[metric].tolist())
            summary[f"{metric}_mean"] = stats["mean"]
            summary[f"{metric}_median"] = stats["median"]
            summary[f"{metric}_std"] = stats["std"]

        summary_rows.append(summary)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        "results/ragas_referencias_summary_by_scenario.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nResultados guardados em:")
    print("results/ragas_referencias_detailed.csv")
    print("results/ragas_referencias_summary_by_scenario.csv")


if __name__ == "__main__":
    main()