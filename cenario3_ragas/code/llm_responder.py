import logging
import re
from dataclasses import dataclass

import ollama

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    query: str
    answer: str
    n_chunks_used: int
    top_score: float
    model: str

    def __str__(self) -> str:
        return (
            f"\n{'=' * 60}\n"
            f"Pergunta : {self.query}\n"
            f"{'─' * 60}\n"
            f"{self.answer}\n"
            f"{'─' * 60}\n"
            f"[Modelo: {self.model} | "
            f"Chunks usados: {self.n_chunks_used} | "
            f"Score top: {self.top_score:.3f}]\n"
            f"{'=' * 60}\n"
        )


class LLMResponder:
    """
    Geração de resposta para o Cenário 3.

    O LLM funciona apenas como sintetizador textual:
    - não gera SQL;
    - não usa regras estruturadas externas;
    - responde exclusivamente com base nos chunks recuperados.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.client = ollama
        self.last_token_counts = {}
        self.last_prompt_debug = {}
        self.last_ollama_metrics = {}
        logger.info("LLMResponder inicializado (modelo: %s).", cfg.llm.model)

    def _count_tokens(self, text: str) -> int:
        if not text:
            return 0
        pieces = re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)
        return len(pieces)

    def respond(self, retrieval):
        context_text = retrieval.to_context_text()

        system_prompt = (
            "És um assistente analítico. "
            "Responde exclusivamente com base no contexto fornecido. "
            "Não inventes valores nem uses conhecimento externo. "
            "Se o contexto não contiver informação suficiente para responder, diz isso claramente. "
            "Quando existirem chunks globais e chunks mensais para a mesma entidade, usa apenas o chunk global — os valores mensais são subconjuntos, não adicionais. "
            "Responde em português de Portugal, de forma clara e objetiva."
        )

        user_message = (
            f"{context_text}\n\n"
            f"Pergunta:\n"
            f"{retrieval.query}\n\n"
            f"Resposta:"
        )

        prompt_text = system_prompt + "\n\n" + user_message

        context_tokens = self._count_tokens(context_text)
        question_tokens = self._count_tokens(retrieval.query)
        system_tokens = self._count_tokens(system_prompt)
        user_prompt_tokens = self._count_tokens(user_message)
        prompt_tokens = self._count_tokens(prompt_text)

        logger.info("TOKEN_METRICS — pergunta_tokens=%d", question_tokens)
        logger.info("TOKEN_METRICS — contexto_tokens=%d", context_tokens)
        logger.info("TOKEN_METRICS — user_prompt_tokens=%d", user_prompt_tokens)
        logger.info("TOKEN_METRICS — system_prompt_tokens=%d", system_tokens)
        logger.info("TOKEN_METRICS — prompt_total_tokens=%d", prompt_tokens)
        logger.info("TOKEN_METRICS — chunks_enviados=%d", len(retrieval.chunks))

        logger.info(
            "A chamar %s (max_tokens=%d)...",
            self.cfg.llm.model,
            self.cfg.llm.max_tokens,
        )

        response = self.client.chat(
            model=self.cfg.llm.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            options={
                "temperature": 0,
                "num_predict": self.cfg.llm.max_tokens,
            },
        )

        answer = response["message"]["content"].strip()
        answer_tokens = self._count_tokens(answer)

        self.last_ollama_metrics = {
            "ollama_prompt_eval_count": response.get("prompt_eval_count"),
            "ollama_eval_count": response.get("eval_count"),
        }

        self.last_token_counts = {
            "question_tokens": question_tokens,
            "context_tokens": context_tokens,
            "user_prompt_tokens": user_prompt_tokens,
            "system_prompt_tokens": system_tokens,
            "prompt_total_tokens": prompt_tokens,
            "chunks_count": len(retrieval.chunks),
            "answer_tokens": answer_tokens,
            "ollama_prompt_eval_count": response.get("prompt_eval_count"),
            "ollama_eval_count": response.get("eval_count"),
        }

        self.last_prompt_debug = {
            "context_block": context_text,
            "user_message": user_message,
            "system_prompt": system_prompt,
            "full_prompt": prompt_text,
        }

        logger.info("TOKEN_METRICS — resposta_tokens_estimados=%d", answer_tokens)
        logger.info("TOKEN_METRICS — ollama_prompt_eval_count=%s", response.get("prompt_eval_count"))
        logger.info("TOKEN_METRICS — ollama_eval_count=%s", response.get("eval_count"))

        top_score = retrieval.scores[0] if retrieval.scores else 0.0

        logger.info("Resposta recebida (%d caracteres).", len(answer))

        return LLMResponse(
            query=retrieval.query,
            answer=answer,
            n_chunks_used=len(retrieval.chunks),
            top_score=top_score,
            model=self.cfg.llm.model,
        )
