import pandas as pd
import unicodedata
import re
from statistics import mean, median, stdev

INPUT = "results/ragas_oficial_detailed_c2.csv"

OUTPUT_DETAILED = "results/ragas_oficial_detailed_clean.csv"
OUTPUT_SUMMARY = "results/ragas_oficial_summary_by_scenario_clean.csv"


def normalize_question(text):
    text = str(text).lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def to_float(value):
    try:
        if pd.isna(value):
            return None

        text = str(value).strip()

        if text == "":
            return None

        # Corrige casos em que o Excel guarda decimais com vírgula.
        text = text.replace(",", ".")

        return float(text)
    except Exception:
        return None


def aggregate(values):
    clean = []

    for value in values:
        number = to_float(value)
        if number is not None:
            clean.append(number)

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


def read_csv_robust(path):
    for sep in [",", ";", "\t"]:
        try:
            df = pd.read_csv(
                path,
                encoding="utf-8-sig",
                sep=sep,
                engine="python"
            )

            if "scenario" in df.columns and "question" in df.columns:
                print(f"CSV lido com separador: {repr(sep)}")
                return df

        except Exception:
            pass

    raise ValueError(
        "Não consegui ler o CSV corretamente. Confirma se o ficheiro existe em "
        "results/ragas_oficial_detailed.csv e se tem as colunas scenario e question."
    )


df = read_csv_robust(INPUT)

df["question_normalized"] = df["question"].apply(normalize_question)

# Remove erro ortográfico específico, se não fizer parte da avaliação final.
df = df[df["question_normalized"] != "numeor de viagens por autocarro"]

# Remove duplicados dentro do mesmo cenário.
df_clean = df.drop_duplicates(
    subset=["scenario", "question_normalized"],
    keep="last"
).copy()

df_clean.to_csv(OUTPUT_DETAILED, index=False, encoding="utf-8-sig")

metric_columns = [
    col for col in [
        "faithfulness",
        "answer_correctness",
        "answer_semantic_similarity",
        "deterministic_data_leakage",
        "retrieval_ms",
        "llm_generation_ms",
        "db_execution_ms",
        "total_ms",
        "context_tokens",
        "ollama_prompt_eval_count",
        "n_chunks_used",
        "top_retrieval_score",
    ]
    if col in df_clean.columns
]

summary_rows = []

for scenario, group in df_clean.groupby("scenario"):
    summary = {
        "scenario": scenario,
        "n": len(group),
    }

    for metric in metric_columns:
        stats = aggregate(group[metric].tolist())
        summary[f"{metric}_mean"] = stats["mean"]
        summary[f"{metric}_median"] = stats["median"]
        summary[f"{metric}_std"] = stats["std"]

    summary_rows.append(summary)

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUTPUT_SUMMARY, index=False, encoding="utf-8-sig")

print("Ficheiros criados:")
print(OUTPUT_DETAILED)
print(OUTPUT_SUMMARY)

print("\nNúmero de perguntas por cenário depois da limpeza:")
print(df_clean.groupby("scenario")["question"].count())