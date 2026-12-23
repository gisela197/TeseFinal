import logging
import re
import ollama


class LLMClient:
    def __init__(self, model="qwen2.5:7b", max_tokens=500):
        self.model = model
        self.max_tokens = max_tokens
        self.logger = logging.getLogger("llm_responder")
        self.system_prompt = (
            "És um especialista em SQL PostgreSQL. "
            "Gerarás apenas uma query SELECT válida. "
            "Tens de respeitar estritamente o schema e as regras fornecidas. "
            "Não inventes colunas, tabelas, joins, datas, IDs, aliases semânticos ou filtros. "
            "Usa sempre nomes totalmente qualificados no formato analytics.<tabela>.<coluna>. "
            "Nunca devolvas explicações, comentários, markdown ou texto extra. "
            "Devolve apenas SQL."
        )

    def estimate_tokens(self, text: str) -> int:
        if not text:
            return 0
        pieces = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        return len(pieces)

    def log_prompt_metrics(self, prompt: str, question: str = "", context_text: str = "", control_metrics: dict | None = None) -> None:
        question_tokens = self.estimate_tokens(question)
        context_tokens = self.estimate_tokens(context_text)
        user_prompt_tokens = self.estimate_tokens(prompt)
        system_prompt_tokens = self.estimate_tokens(self.system_prompt)
        prompt_total_tokens = user_prompt_tokens + system_prompt_tokens

        if question:
            self.logger.info("TOKEN_METRICS — pergunta_tokens=%s", question_tokens)
        if context_text:
            self.logger.info("TOKEN_METRICS — contexto_tokens=%s", context_tokens)

        self.logger.info("TOKEN_METRICS — user_prompt_tokens=%s", user_prompt_tokens)
        self.logger.info("TOKEN_METRICS — system_prompt_tokens=%s", system_prompt_tokens)
        self.logger.info("TOKEN_METRICS — prompt_total_tokens=%s", prompt_total_tokens)

        if control_metrics:
            formatted = " | ".join(f"{key}={value}" for key, value in control_metrics.items())
            if formatted:
                self.logger.info("TOKEN_METRICS — %s", formatted)

    def generate_sql(self, prompt: str, question: str = "", context_text: str = "", control_metrics: dict | None = None) -> str:
        self.log_prompt_metrics(
            prompt=prompt,
            question=question,
            context_text=context_text,
            control_metrics=control_metrics,
        )

        self.logger.info("A chamar %s (max_tokens=%s)...", self.model, self.max_tokens)

        response = ollama.chat(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            options={
                "temperature": 0,
                "num_predict": self.max_tokens,
            },
        )

        self.last_ollama_metrics = {
            "ollama_prompt_eval_count": response.get("prompt_eval_count"),
            "ollama_eval_count": response.get("eval_count"),
        }

        raw = response["message"]["content"]

        # Descomenta estas duas linhas apenas para debugging local.
        # print("\nDEBUG RAW LLM RESPONSE:")
        # print(repr(raw))

        self.logger.info("TOKEN_METRICS — resposta_tokens_estimados=%s", self.estimate_tokens(raw))

        if response.get("prompt_eval_count") is not None:
            self.logger.info("TOKEN_METRICS — ollama_prompt_eval_count=%s", response.get("prompt_eval_count"))
        if response.get("eval_count") is not None:
            self.logger.info("TOKEN_METRICS — ollama_eval_count=%s", response.get("eval_count"))

        self.logger.info("Resposta recebida (%s caracteres).", len(raw))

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
        if ";" in sql:
            sql = sql[:sql.rfind(";") + 1]
        else:
            sql = sql.rstrip() + ";"
        return sql.strip()

    def _validate_sql(self, sql: str) -> None:
        sql_upper = sql.upper()
        if not sql_upper.startswith("SELECT"):
            raise ValueError(f"O LLM não devolveu uma query SELECT válida: {sql}")
        forbidden = ["INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "TRUNCATE ", "CREATE "]
        for token in forbidden:
            if token in sql_upper:
                raise ValueError(f"O LLM devolveu SQL com operação proibida ({token.strip()}): {sql}")
