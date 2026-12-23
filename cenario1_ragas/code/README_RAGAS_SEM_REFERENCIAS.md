# Avaliação RAGAS sem referências pré-guardadas — versão Ollama puro

Esta versão usa apenas modelos locais via Ollama:

- **Qwen**: modelo gerador do cenário RAG/Text-to-SQL, configurado em `llm_client.py`.
- **Llama**: modelo juiz da avaliação RAGAS/LLM-as-a-judge, configurado em `ragas_sem_referencias_eval.py`.

Não é usada uma conta OpenAI nem modelos OpenAI.

## Instalação recomendada no Windows

Cria o ambiente com Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
```

Instala as dependências sem `openai`:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ragas.txt
```

Instala o RAGAS sem puxar automaticamente o `scikit-network`:

```powershell
.\.venv\Scripts\python.exe -m pip install ragas --no-deps
```

Se já tinhas instalado dependências OpenAI por engano, podes remover:

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y openai langchain-openai
```

## Modelos Ollama

Descarrega os modelos:

```powershell
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
```

Se quiseres embeddings locais para outras métricas no futuro:

```powershell
ollama pull nomic-embed-text
```

## Execução

Corre o cenário:

```powershell
.\.venv\Scripts\python.exe core.py
```

Avalia com Llama como juiz:

```powershell
.\.venv\Scripts\python.exe ragas_sem_referencias_eval.py --input data/ragas_eval_records.jsonl
```

Para testar só um registo:

```powershell
.\.venv\Scripts\python.exe ragas_sem_referencias_eval.py --input data/ragas_eval_records.jsonl --limit 1
```

Para usar outro Llama:

```powershell
.\.venv\Scripts\python.exe ragas_sem_referencias_eval.py --input data/ragas_eval_records.jsonl --judge-model llama3.2:3b
```

## Indicadores

- `faithfulness`: métrica RAGAS com Llama via `langchain-ollama`.
- `answer_correctness_proxy`: juiz Llama sem resposta correta pré-guardada.
- `ambiguity_handling`: juiz Llama para detetar e avaliar tratamento de ambiguidade.
- tempos, tokens e data leakage: calculados fora do RAGAS.
