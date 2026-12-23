"""
config.py — Configuração central do Cenário 3.

Cenário 3 = RAG clássico vectorial puro sobre o DW de transportes.
A ligação à BD está preparada para o PostgreSQL local em Docker,
igual aos restantes cenários da avaliação.
"""

import os
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class DBConfig:
    host: str = "localhost"
    port: int = 5432
    database: str = "baas"
    user: str = "postgres"
    password: str = "postgres"
    schema: str = "analytics"
    sslmode: str = "prefer"


@dataclass
class EmbeddingConfig:
    model_name: str = "intfloat/multilingual-e5-base"
    vector_dim: int = 768
    normalize: bool = True
    batch_size: int = 64


@dataclass
class RetrieverConfig:
    top_k: int = 15
    min_score: float = 0.35


@dataclass
class LLMConfig:
    model: str = "qwen2.5:14b"
    max_tokens: int = 512
    system_prompt: str = (
        "És um assistente analítico especializado em dados de transportes públicos. "
        "Respondes EXCLUSIVAMENTE com base no contexto de dados fornecido. "
        "Nunca inventas valores. "
        "Se os dados não forem suficientes para responder, dizes claramente o que está disponível e o que não está. "
        "Responde sempre em português de Portugal, de forma clara e estruturada."
    )


@dataclass
class RAGConfig:
    db: DBConfig = field(default_factory=DBConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    index_cache_path: Optional[str] = os.getenv("RAG_INDEX_CACHE", "./rag_index_cache")


config = RAGConfig()
