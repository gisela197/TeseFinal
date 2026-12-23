import json


def _build_compact_graph_for_prompt(graph_package: dict) -> dict:
    signal_subgraph = graph_package.get("signal_subgraph") or {}
    selected_metric = graph_package.get("selected_metric")
    selected_contexts = graph_package.get("selected_contexts", [])
    priority_nodes = graph_package.get("priority_nodes") or []

    compact_graph = {
        "metric": selected_metric,
        "base_table": signal_subgraph.get("base_table"),
        "from_clause": signal_subgraph.get("from_clause"),
        "valid_contexts": signal_subgraph.get("valid_contexts", selected_contexts),
        "tables": signal_subgraph.get("tables", []),
        "joins": signal_subgraph.get("joins", []),
        "group_by_fields": signal_subgraph.get("group_by_fields", []),
        "where_clauses": signal_subgraph.get("where_clauses", []),
        "metric_expression": signal_subgraph.get("metric_expression"),
        "resolved_aggregation": signal_subgraph.get("resolved_aggregation"),
        "priority_nodes": priority_nodes,
        "select_fields": [
            {
                "alias": field.get("alias"),
                "sql": field.get("sql")
            }
            for field in signal_subgraph.get("select_fields", [])
        ],
    }

    return compact_graph


def _build_metric_scenarios_text(graph_package: dict) -> str:
    scenarios = graph_package.get("metric_scenarios", [])
    lines = []

    if not scenarios:
        return "- nenhum"

    for idx, scenario in enumerate(scenarios, start=1):
        subgraph = scenario.get("signal_subgraph") or {}
        candidate = scenario.get("candidate") or {}
        lines.append(f"CENARIO_{idx}:")
        lines.append(f"- METRICA: {scenario.get('metric_name')}")
        lines.append(f"- SCORE_LEXICAL: {candidate.get('score')}")
        lines.append(f"- AGREGACAO_RESOLVIDA: {subgraph.get('resolved_aggregation')}")
        lines.append(f"- EXPRESSAO_DA_METRICA: {subgraph.get('metric_expression')}")
        lines.append(f"- TABELA_BASE: {subgraph.get('base_table')}")
        lines.append(f"- CONTEXTOS_VALIDOS: {subgraph.get('valid_contexts', [])}")

        tables = subgraph.get("tables", [])
        joins = subgraph.get("joins", [])
        where_clauses = subgraph.get("where_clauses", [])
        group_by_fields = subgraph.get("group_by_fields", [])
        select_fields = subgraph.get("select_fields", [])

        lines.append("- SELECT_SUGERIDO:")
        if select_fields:
            for field in select_fields:
                lines.append(f"  * {field['sql']} AS {field['alias']}")
        else:
            lines.append("  * nenhum")

        lines.append("- TABELAS_AUTORIZADAS:")
        if tables:
            for table in tables:
                lines.append(f"  * analytics.{table}")
        else:
            lines.append("  * nenhuma")

        lines.append("- JOINS_AUTORIZADOS:")
        if joins:
            for join_sql in joins:
                lines.append(f"  * {join_sql}")
        else:
            lines.append("  * nenhum")

        lines.append("- WHERE_OBRIGATORIO:")
        if where_clauses:
            for clause in where_clauses:
                lines.append(f"  * {clause}")
        else:
            lines.append("  * nenhum")

        lines.append("- GROUP_BY_POSSIVEL:")
        if group_by_fields:
            for field in group_by_fields:
                lines.append(f"  * {field}")
        else:
            lines.append("  * nenhum")

        warnings = scenario.get("warnings", [])
        if warnings:
            lines.append("- AVISOS:")
            for warning in warnings:
                lines.append(f"  * {warning}")

        lines.append("")

    return "\n".join(lines).strip()


def build_prompt(
    user_question: str,
    graph_package: dict,
    db
) -> str:
    signal_subgraph = graph_package.get("signal_subgraph") or {}
    priority_nodes = graph_package.get("priority_nodes") or []

    metric_name = signal_subgraph.get("metric_name")
    base_table = signal_subgraph.get("base_table")
    from_clause = signal_subgraph.get("from_clause") or (f"FROM analytics.{base_table}" if base_table else None)

    tables = signal_subgraph.get("tables", [])
    joins = signal_subgraph.get("joins", [])
    select_fields = signal_subgraph.get("select_fields", [])
    group_by_fields = signal_subgraph.get("group_by_fields", [])
    where_clauses = signal_subgraph.get("where_clauses", [])
    ranking = signal_subgraph.get("ranking") or {}
    warnings = signal_subgraph.get("warnings", [])
    valid_contexts = signal_subgraph.get("valid_contexts", [])

    all_tables = set(tables)
    for scenario in graph_package.get("metric_scenarios", []):
        for table in (scenario.get("signal_subgraph") or {}).get("tables", []):
            all_tables.add(table)

    schema_text = db.format_schema_for_prompt(sorted(all_tables)) if all_tables else "Sem tabelas identificadas."

    compact_graph = _build_compact_graph_for_prompt(graph_package)
    compact_graph_text = json.dumps(
        compact_graph,
        ensure_ascii=False,
        separators=(",", ":")
    )

    scenarios_text = _build_metric_scenarios_text(graph_package)

    lines = []

    lines.append("Gera uma única query SQL PostgreSQL válida.")
    lines.append("Usa apenas as tabelas, colunas, joins e regras explicitamente fornecidas.")
    lines.append("Não inventes tabelas, colunas, joins, filtros, datas, IDs ou aliases semânticos.")
    lines.append("Usa sempre nomes totalmente qualificados com analytics.<tabela>.<coluna>.")
    lines.append("Devolve apenas SQL.")
    lines.append("")

    lines.append("REGRAS OBRIGATÓRIAS:")
    lines.append("- A query deve responder exatamente à pergunta original do utilizador.")
    lines.append("- Primeiro escolhe o melhor cenário semântico entre os cenários candidatos abaixo.")
    lines.append("- Não assumes que a métrica principal indicada seja sempre a correta; podes escolher outro cenário candidato se ele estiver semanticamente mais alinhado com a pergunta.")
    lines.append("- Dá prioridade ao cenário cuja métrica e agregação resolvida melhor correspondam à intenção da pergunta.")
    lines.append("- A query tem de começar por SELECT.")
    lines.append("- A query tem obrigatoriamente de incluir FROM analytics.<tabela_base>.")
    lines.append("- Usa apenas a tabela base, joins, filtros e campos do cenário que escolheres.")
    lines.append("- Usa obrigatoriamente todos os campos de SELECT_SUGERIDO do cenário escolhido.")
    lines.append("- Não podes remover campos de contexto de SELECT_SUGERIDO.")
    lines.append("- Se SELECT_SUGERIDO tiver uma métrica agregada e um contexto, a query tem obrigatoriamente de incluir ambos no SELECT.")
    lines.append("- Se SELECT_SUGERIDO tiver campos de contexto, esses campos têm obrigatoriamente de aparecer no GROUP BY.")
    lines.append("- Nunca devolvas uma agregação global se a pergunta pedir resultados por contexto, como 'por autocarro', 'por mês' ou 'por rota'.")
    lines.append("- Se existir uma cláusula WHERE obrigatória, ela tem de aparecer na query.")
    lines.append("- Nunca inventes filtros temporais se a pergunta não os pedir.")
    lines.append("- Nunca uses joins errados entre chave técnica e identificador de negócio.")
    lines.append("- Se existir RANKING_OBRIGATORIO, tens obrigatoriamente de incluir ORDER BY e LIMIT na query final.")
    lines.append("- Perguntas com 'maior', 'menor', 'top', 'mais' ou 'menos' exigem ORDER BY e LIMIT quando o subgrafo indicar ranking.")
    lines.append("- Devolve apenas uma query SELECT PostgreSQL.")
    lines.append("")

    lines.append("PERGUNTA_ORIGINAL_DO_UTILIZADOR:")
    lines.append(user_question)
    lines.append("")

    lines.append("CENARIOS_SEMANTICOS_CANDIDATOS:")
    lines.append(scenarios_text)
    lines.append("")

    lines.append(f"METRICA_PRIMARIA_ATUAL: {metric_name}")
    lines.append(f"TABELA_BASE_PRIMARIA_ATUAL: {base_table}")
    lines.append(f"FROM_OBRIGATORIO_PRIMARIO: {from_clause}")
    lines.append(f"CONTEXTOS_VALIDOS_PRIMARIOS: {valid_contexts}")
    lines.append("")

    lines.append("TABELAS_AUTORIZADAS_GLOBAIS:")
    if all_tables:
        for table in sorted(all_tables):
            lines.append(f"- analytics.{table}")
    else:
        lines.append("- nenhuma")

    lines.append("")
    lines.append("SELECT_SUGERIDO_CENARIO_PRIMARIO:")
    if select_fields:
        for field in select_fields:
            lines.append(f"- {field['sql']} AS {field['alias']}")
    else:
        lines.append("- nenhum")

    lines.append("")
    lines.append("JOINS_AUTORIZADOS_CENARIO_PRIMARIO:")
    if joins:
        for join_sql in joins:
            lines.append(f"- {join_sql}")
    else:
        lines.append("- nenhum")

    lines.append("")
    lines.append("GROUP_BY_OBRIGATORIO_CENARIO_PRIMARIO_SE_EXISTIREM_COLUNAS_NAO_AGREGADAS_NO_SELECT:")
    if group_by_fields:
        for field in group_by_fields:
            lines.append(f"- {field}")
    else:
        lines.append("- nenhum")

    lines.append("")
    lines.append("WHERE_OBRIGATORIO_OU_SUGERIDO_CENARIO_PRIMARIO:")
    if where_clauses:
        for clause in where_clauses:
            lines.append(f"- {clause}")
    else:
        lines.append("- nenhum")

    lines.append("")
    lines.append("SCHEMA_REAL:")
    lines.append(schema_text)

    lines.append("")
    lines.append("SUBGRAFO_RELEVANTE_JSON_CENARIO_PRIMARIO:")
    lines.append(compact_graph_text)
    
    lines.append("")
    lines.append("RANKING_OBRIGATORIO:")
    if ranking:
        lines.append(f"- ORDER BY {ranking.get('order_by_alias')} {ranking.get('direction', 'DESC')}")
        lines.append(f"- LIMIT {ranking.get('limit', 1)}")
    else:
        lines.append("- nenhum")

    if warnings:
        lines.append("")
        lines.append("AVISOS_SEMANTICOS_CENARIO_PRIMARIO:")
        for warning in warnings:
            lines.append(f"- {warning}")

    lines.append("")
    lines.append("INSTRUÇÃO FINAL:")
    lines.append("Escolhe o melhor cenário semântico e gera a query SQL usando obrigatoriamente todos os campos de SELECT_SUGERIDO, todos os JOINS_AUTORIZADOS necessários, todos os WHERE_OBRIGATORIOS e todos os GROUP_BY_POSSIVEIS do cenário escolhido.")

    return "\n".join(lines)