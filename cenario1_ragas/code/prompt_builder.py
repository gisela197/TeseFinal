import json

def build_prompt(user_question: str, baseline_package: dict, db, return_debug: bool = False):

    signal_subgraph = baseline_package.get("signal_subgraph") or {}

    metric_name = signal_subgraph.get("metric_name")
    metric_expression = signal_subgraph.get("metric_expression")
    base_table = signal_subgraph.get("base_table")
    tables = signal_subgraph.get("tables", [])
    joins = signal_subgraph.get("joins", [])
    select_fields = signal_subgraph.get("select_fields", [])
    group_by_fields = signal_subgraph.get("group_by_fields", [])
    where_clauses = signal_subgraph.get("where_clauses", [])

    schema_text = db.format_schema_for_prompt(sorted(tables)) if tables else "Sem tabelas identificadas."

    instruction_lines = [
        "Gera uma única query SQL PostgreSQL válida.",
        "Usa apenas as tabelas, colunas e joins fornecidos.",
        "Usa nomes totalmente qualificados no formato analytics.<tabela>.<coluna>.",
        "Não inventes tabelas, colunas ou joins fora do schema fornecido.",
        "Usa os campos de SELECT_SUGERIDO quando existirem.",
        "Se usares campos não agregados de SELECT_SUGERIDO juntamente com agregações, usa GROUP_BY_SE_NECESSARIO.",
        "Se existir WHERE_OBRIGATORIO, tens obrigatoriamente de incluir essas condições na cláusula WHERE da query.",
        "Devolve apenas SQL.",
        "",
    ]

    question_lines = [f"PERGUNTA: {user_question}", ""]

    context_lines = [
        f"METRICA_IDENTIFICADA: {metric_name or 'desconhecida'}",
        f"EXPRESSAO_BASE_DA_METRICA: {metric_expression or 'desconhecida'}",
        f"TABELA_BASE: {base_table or 'desconhecida'}",
        "",
        "TABELAS_DO_SUBGRAFO:",
    ]

    if tables:
        for table_name in tables:
            context_lines.append(f"- analytics.{table_name}")
    else:
        context_lines.append("- nenhuma")

    context_lines.extend(["", "JOINS_DO_SUBGRAFO:"])
    if joins:
        for join_sql in joins:
            context_lines.append(f"- {join_sql}")
    else:
        context_lines.append("- nenhum")

    context_lines.extend(["", "SELECT_SUGERIDO:"])
    if select_fields:
        for field in select_fields:
            alias = field.get("alias")
            sql = field.get("sql")
            if alias and sql:
                context_lines.append(f"- {sql} AS {alias}")
    else:
        context_lines.append("- nenhum")

    context_lines.extend(["", "GROUP_BY_SE_NECESSARIO:"])
    if group_by_fields:
        for field_sql in group_by_fields:
            context_lines.append(f"- {field_sql}")
    else:
        context_lines.append("- nenhum")

    context_lines.extend(["", "WHERE_OBRIGATORIO:"])
    if where_clauses:
        for clause in where_clauses:
            context_lines.append(f"- {clause}")
    else:
        context_lines.append("- nenhum")

    context_lines.extend(["", "SCHEMA_REDUZIDO:", schema_text])

    closing_lines = [
        "",
        "INSTRUÇÃO FINAL:",
        "Gera a query SQL para responder à pergunta usando apenas a informação anterior.",
    ]

    context_block = "\n".join(context_lines)
    full_prompt = "\n".join(instruction_lines + question_lines + context_lines + closing_lines)

    if not return_debug:
        return full_prompt

    debug = {
        "question_block": "\n".join(question_lines),
        "context_block": context_block,
        "instruction_block": "\n".join(instruction_lines),
        "closing_block": "\n".join(closing_lines),
        "full_prompt": full_prompt,
        "tables_count": len(tables),
        "joins_count": len(joins),
        "select_fields_count": len(select_fields),
    }
    return full_prompt, debug