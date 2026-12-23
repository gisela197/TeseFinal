import re
from typing import Dict

from semantic_model import normalize_text

METRIC_THRESHOLD = 0.22


class QuestionNormalizer:
    """
    Normalizador básico do Cenário 1.

    Não faz retrieval.
    Não injeta context hints.
    Não cria variantes semânticas enriquecidas.
    A seleção de métricas e contextos fica apenas no graph_retriever.
    """

    def _is_gibberish(self, question: str) -> bool:
        normalized = normalize_text(question)
        if len(normalized) < 4:
            return True
        tokens = re.findall(r"\b\w+\b", normalized)
        meaningful = sum(1 for token in tokens if len(token) >= 3)
        return meaningful == 0

    def normalize(self, question: str) -> Dict[str, object]:
        base = normalize_text(question)

        return {
            "original": question,
            "base": base,
            "semantic": "",
            "variants": [question, base] if question != base else [base],
            "best_metric": None,
            "metric_score": 0.0,
            "top_metric_candidates": [],
            "context_hints": [],
            "top_context_candidates": [],
            "analytical_intent": {},
            "is_valid": not self._is_gibberish(question),
        }


normalizer = QuestionNormalizer()
