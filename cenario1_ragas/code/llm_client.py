import logging
import re
import ollama


class LLMClient:
    def __init__(self, model="qwen2.5:7b"):
        self.model = model
        self.logger = logging.getLogger("llm_responder")
        self.system_prompt = (
            "És um especialista em SQL PostgreSQL. "
            "Gerarás apenas uma query SELECT válida. "
            "Usa apenas o schema e o contexto fornecidos. "
            "Não inventes tabelas, colunas, joins ou filtros. "
            "Usa nomes totalmente qualificados no formato analytics.<tabela>.<coluna>. "
            "Devolve apenas SQL."
        )

    def estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        return len(re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE))

    def generate_sql(self, prompt: str) -> str:
        self.logger.info("A chamar %s...", self.model)
        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0, "num_predict": 300},
        )

        self.last_ollama_metrics = {
            "ollama_prompt_eval_count": response.get("prompt_eval_count"),
            "ollama_eval_count": response.get("eval_count"),
        }

        raw = response["message"]["content"]

        self.logger.info("TOKEN_METRICS — resposta_tokens=%s", self.estimate_tokens(raw))
        if response.get("prompt_eval_count") is not None:
            self.logger.info("TOKEN_METRICS — ollama_prompt_eval_count=%s", response.get("prompt_eval_count"))
        if response.get("eval_count") is not None:
            self.logger.info("TOKEN_METRICS — ollama_eval_count=%s", response.get("eval_count"))

        sql = self._extract_sql(raw)
        self._validate_sql(sql)
        return sql

    def _extract_sql(self, raw: str) -> str:
        sql = raw.strip()
        if "```sql" in sql:
            sql = sql.split("```sql", 1)[1]
        if "```" in sql:
            sql = sql.split("```", 1)[0]
        sql = sql.strip().replace('"""', "").strip()
        match = re.search(r"(SELECT\s.+)", sql, flags=re.IGNORECASE | re.DOTALL)
        if match:
            sql = match.group(1).strip()
        return sql[:sql.rfind(";") + 1].strip() if ";" in sql else sql.rstrip() + ";"

    def _validate_sql(self, sql: str) -> None:
        sql_upper = sql.upper()
        if not sql_upper.startswith("SELECT"):
            raise ValueError(f"O LLM não devolveu uma query SELECT válida: {sql}")
        for token in ["INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "TRUNCATE ", "CREATE "]:
            if token in sql_upper:
                raise ValueError(f"SQL com operação proibida ({token.strip()}): {sql}")