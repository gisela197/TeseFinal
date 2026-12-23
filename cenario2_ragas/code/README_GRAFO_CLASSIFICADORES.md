# Cenário 2 — Grafo principal classificado + subgrafo dinâmico

Esta versão aproxima o Cenário 2 da abordagem do artigo: existe um grafo semântico principal enriquecido com classificadores C1/C2/C3, e para cada pergunta é extraído um subgrafo específico.

## Fluxo

1. `DBExecutor` lê metadados reais da BD.
2. `semantic_model` inicializa objetos físicos, joins e classificadores.
3. `graph_builder` cria o grafo principal com métricas, contextos, tabelas, joins e nós de classificadores.
4. `graph_retriever` usa embeddings e pontuação de caminhos no grafo para escolher o melhor subgrafo.
5. `prompt_builder` envia só o subgrafo ao LLM.
6. `core` valida estruturalmente a SQL antes de executar.

## Configuração principal

- `config/classifier_policy.json`: classificadores, prioridades e pesos do score do caminho.
- `config/semantic_metrics.json`: métricas semânticas.
- `config/semantic_contexts.json`: contextos/dimensões.
- `config/semantic_overrides.json`: exceções semânticas, como joins temporais e colunas temporais principais.
