# Cenário 2 — RAG + RAGAS oficial

Esta pasta contém o Cenário 2 preparado para correr localmente com PostgreSQL/Docker, Ollama e avaliação RAGAS oficial.

## Modelos

- Gerador SQL: `qwen2.5:7b`
- Juiz RAGAS: `mistral:7b`
- Embeddings RAGAS: `sentence-transformers/all-MiniLM-L6-v2`

## Importante sobre a pasta `config/`

O Cenário 2 depende dos ficheiros JSON de configuração em `config/`, nomeadamente:

- `model_settings.json`
- `classifier_policy.json`
- `semantic_rules.json`
- `intent_patterns.json`
- `semantic_overrides.json`
- `semantic_metrics.json`
- `semantic_contexts.json`

Estes ficheiros não foram incluídos porque não foram enviados nesta conversa. Copia a tua pasta `config/` original para dentro desta pasta `code/` antes de correr o cenário.

## Base de dados local

O ficheiro `db_executor.py` está configurado para:

```python
host = "localhost"
port = 5432
dbname = "baas"
user = "postgres"
password = "postgres"
```

Se o container estiver mapeado para outra porta, muda apenas a porta.

## Instalação

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

## Modelos Ollama

```powershell
ollama pull qwen2.5:7b
ollama pull mistral:7b
```

## Correr o cenário

```powershell
python core.py
```

O cenário guarda automaticamente os registos para avaliação em:

```text
data/ragas_eval_records.jsonl
```

## Avaliar com RAGAS oficial

Teste com 1 registo:

```powershell
python ragas_oficial.py --input data\ragas_eval_records.jsonl --model mistral:7b --limit 1
```

Avaliação completa:

```powershell
python ragas_oficial.py --input data\ragas_eval_records.jsonl --model mistral:7b
```

Se quiseres ver o erro completo quando uma métrica falhar:

```powershell
python ragas_oficial.py --input data\ragas_eval_records.jsonl --model mistral:7b --raise-exceptions
```

## Resultados

O RAGAS gera:

```text
results/ragas_oficial_detailed.csv
results/ragas_oficial_summary_by_scenario.csv
```

Métricas oficiais usadas:

- `faithfulness`
- `answer_correctness`
- `answer_similarity`

A coluna `is_ambiguous_question` é apenas uma etiqueta para filtrar perguntas ambíguas. Não é uma métrica nova.
