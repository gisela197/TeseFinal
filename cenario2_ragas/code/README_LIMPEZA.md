# Alterações de limpeza e consolidação

Esta versão remove módulos que estavam fora do pipeline principal e consolida a lógica do Cenário 2.

## Removido
- `question_normalizer.py`: não era chamado pelo pipeline principal.
- `requirement_router.py`: dependia de requisitos que já não são usados; o embedding engine deixou de criar índice de requisitos.
- `TABLE_STATS` e `_cardinality_score`: removidos para evitar row counts fixos e desatualizados no código.

## Mantido
- `classifier_policy.json`: define classificadores C1/C2/C3 de forma configurável.
- `semantic_rules.json`: concentra regras linguísticas configuráveis, incluindo agregações e granularidade temporal.
- `model_settings.json`: controla `embedding_model` e `llm_model`.

## Ajustes técnicos
- `core.py` passa a usar `config/model_settings.json` para escolher o LLM.
- `db_executor.py` passa a usar metadados reais da base de dados para escolher colunas temporais.
- `embedding_engine.py` deixou de manter índice de requisitos vazio.
- `graph_builder.py`, `graph_retriever.py` e `prompt_builder.py` deixaram de depender de `c1_value`, `c2_cardinality` e `c3_access`.
