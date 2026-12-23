import argparse
import json
import os
import re
import unicodedata
from difflib import get_close_matches
from statistics import mean, median, stdev
from typing import Any, Optional

import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig

try:
    from ragas.metrics import faithfulness, answer_correctness, answer_similarity
except ImportError:
    from ragas.metrics import Faithfulness, AnswerCorrectness

    faithfulness = Faithfulness()
    answer_correctness = AnswerCorrectness()

    try:
        from ragas.metrics import SemanticSimilarity
        answer_similarity = SemanticSimilarity()
    except ImportError:
        try:
            from ragas.metrics import AnswerSimilarity
            answer_similarity = AnswerSimilarity()
        except ImportError as exc:
            raise ImportError(
                "Não foi possível importar a métrica de similaridade semântica do RAGAS."
            ) from exc

from langchain_community.chat_models import ChatOllama
from langchain_community.embeddings import HuggingFaceEmbeddings


JUDGE_MODEL = "mistral:7b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# ---------------------------------------------------------------------
# Normalização de perguntas e respostas de referência
# ---------------------------------------------------------------------

def normalize_question(text: str) -> str:
    if not text:
        return ""
    text = text.lower().strip()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


REFERENCE_ANSWERS = {
    normalize_question("Número de viagens por autocarro"): """
bus | bookings
003 | 282
002 | 127
005 | 29
001 | 25
006 | 20
004 | 1
""",

    normalize_question("Soma da distância percorrida por autocarro"): """
bus | distancia_total_km
004 | 0
002 | 549.1708926
006 | 236.94506657
001 | 231.61946760
005 | 1785.8382579
003 | 1711.8172520
""",

    normalize_question("Média da distância percorrida por autocarro"): """
bus | distancia_media_km
004 | 0
002 | 4.3241802573
006 | 11.847253328
001 | 9.2647787040
005 | 61.580629585
003 | 6.0702739433
""",

    normalize_question("Carga média de bateria no início das viagens por autocarro"): """
bus | carga_media_bateria_inicio
004 | NULL
002 | 0.7511023622
006 | 0.9200000000
001 | 0.5600000000
005 | 0.3393103448
003 | 0.6278918918
""",

    normalize_question("Consumo de bateria por veículo"): """
vehicle | consumo_total_bateria_kw
004 | 0
002 | 21.590000000
006 | 13.000000000
001 | 7.7499999999
005 | 3.1900000000
003 | 39.420000000
""",

    normalize_question("Número total de viagens no mês de janeiro"): """
numero_viagens_janeiro
8
""",

    normalize_question("Número total de viagens por autocarro no mês de fevereiro"): """
bus | numero_viagens_fevereiro
002 | 14
003 | 161
""",

    normalize_question("Distância média percorrida por mês"): """
mes | distancia_media_km
1 | 3.7807460176
2 | 4.6657596890
3 | 12.188162867
""",

    normalize_question("Número total de alertas no mês de março"): """
total_alertas_marco
4046
""",

    normalize_question("Autocarro com maior consumo total de bateria"): """
bus | consumo_total_bateria_kw
003 | 39.42000000
""",

    normalize_question("Distância máxima registada por cada autocarro"): """
bus | maior_distancia_registada_km
005 | 742.93695247
006 | 11.847253328
001 | 9.2647787040
003 | 8.8251017232
002 | 4.3241814919
004 | 0
""",

    normalize_question("Autocarro com maior número de viagens"): """
bus | numero_viagens
003 | 282
""",

    normalize_question("Top 3 autocarros com mais viagens"): """
bus | numero_viagens
003 | 282
002 | 127
005 | 29
""",

    normalize_question("Eficiência energética por autocarro"): """
bus | efficiency_kwh_per_km
004 | NULL
002 | 0.0393138097
006 | 0.054865037
001 | 0.0334600544
005 | 0.0017862759
003 | 0.0230281590
""",

    normalize_question("Número total de alertas"): """
total_alertas
4057
""",

    normalize_question("Lag do pipeline"): """
watermark_lag_minutes
Valor variável. Aceitar uma resposta numérica em minutos para o lag do pipeline, uma vez que este valor pode variar ao longo do tempo.
""",
}


# ---------------------------------------------------------------------
# Perguntas ambíguas
# ---------------------------------------------------------------------
# A ambiguidade NÃO é uma métrica RAGAS própria.
# Estas perguntas são apenas marcadas com is_ambiguous_question=True
# para poderes filtrar esse subconjunto no CSV e comparar as mesmas
# métricas oficiais: faithfulness, answer_correctness e answer_similarity.
# ---------------------------------------------------------------------

AMBIGUOUS_REFERENCE_ANSWERS = {
    normalize_question("Quantas deslocações realizou cada autocarro?"): """
bus | bookings
003 | 282
002 | 127
005 | 29
001 | 25
006 | 20
004 | 1
""",

    normalize_question("Viagens por veículo"): """
bus | bookings
003 | 282
002 | 127
005 | 29
001 | 25
006 | 20
004 | 1
""",

    normalize_question("Que volume de circulação teve cada veículo?"): """
bus | bookings
003 | 282
002 | 127
005 | 29
001 | 25
006 | 20
004 | 1
""",

    normalize_question("Distância total por autocarro"): """
bus | distancia_total_km
004 | 0
002 | 549.1708926
006 | 236.94506657
001 | 231.61946760
005 | 1785.8382579
003 | 1711.8172520
""",

    normalize_question("Quantos quilómetros percorreu cada autocarro no total?"): """
bus | distancia_total_km
004 | 0
002 | 549.1708926
006 | 236.94506657
001 | 231.61946760
005 | 1785.8382579
003 | 1711.8172520
""",

    normalize_question("Mostra a distância total de cada veículo"): """
bus | distancia_total_km
004 | 0
002 | 549.1708926
006 | 236.94506657
001 | 231.61946760
005 | 1785.8382579
003 | 1711.8172520
""",

    normalize_question("Quantos alertas houve em março?"): """
total_alertas_marco
4046
""",

    normalize_question("Mostra o número de alertas durante o mês de março"): """
total_alertas_marco
4046
""",

    normalize_question("Qual é o autocarro que mais bateria consumiu no total?"): """
bus | consumo_total_bateria_kw
003 | 39.42000000
""",

    normalize_question("Qual foi o autocarro que gastou mais bateria no total?"): """
bus | consumo_total_bateria_kw
003 | 39.42000000
""",

    normalize_question("Qual foi a maior distância feita por cada autocarro?"): """
bus | maior_distancia_registada_km
005 | 742.93695247
006 | 11.847253328
001 | 9.2647787040
003 | 8.8251017232
002 | 4.3241814919
004 | 0
""",

    normalize_question("Mostra a distância máxima de cada veículo"): """
bus | maior_distancia_registada_km
005 | 742.93695247
006 | 11.847253328
001 | 9.2647787040
003 | 8.8251017232
002 | 4.3241814919
004 | 0
""",

    normalize_question("Qual o nível médio de bateria à partida, para cada autocarro?"): """
bus | carga_media_bateria_inicio
004 | NULL
002 | 0.7511023622
006 | 0.9200000000
001 | 0.5600000000
005 | 0.3393103448
003 | 0.6278918918
""",

    normalize_question("Com quanta bateria tende cada veículo a iniciar serviço?"): """
bus | carga_media_bateria_inicio
004 | NULL
002 | 0.7511023622
006 | 0.9200000000
001 | 0.5600000000
005 | 0.3393103448
003 | 0.6278918918
""",

    normalize_question("Estado médio de carga no arranque das viagens, por viatura"): """
bus | carga_media_bateria_inicio
004 | NULL
002 | 0.7511023622
006 | 0.9200000000
001 | 0.5600000000
005 | 0.3393103448
003 | 0.6278918918
""",

    normalize_question("Qual foi o veículo mais utilizado em número de viagens?"): """
bus | numero_viagens
003 | 282
""",

    normalize_question("Quem fez mais viagens?"): """
bus | numero_viagens
003 | 282
""",
}


def get_reference_answer(question: str) -> Optional[str]:
    key = normalize_question(question)

    if key in AMBIGUOUS_REFERENCE_ANSWERS:
        return AMBIGUOUS_REFERENCE_ANSWERS[key].strip()

    if key in REFERENCE_ANSWERS:
        return REFERENCE_ANSWERS[key].strip()

    all_references = {**REFERENCE_ANSWERS, **AMBIGUOUS_REFERENCE_ANSWERS}
    matches = get_close_matches(key, all_references.keys(), n=1, cutoff=0.78)

    if matches:
        return all_references[matches[0]].strip()

    return None


def is_ambiguous_question(question: str) -> bool:
    key = normalize_question(question)

    if key in AMBIGUOUS_REFERENCE_ANSWERS:
        return True

    matches = get_close_matches(key, AMBIGUOUS_REFERENCE_ANSWERS.keys(), n=1, cutoff=0.78)
    return bool(matches)


# ---------------------------------------------------------------------
# Utilitários gerais
# ---------------------------------------------------------------------

def load_jsonl(path: str, limit: Optional[int] = None) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
            if limit and len(records) >= limit:
                break
    return records


def to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str, indent=2)


def normalize_value(value: Any) -> str:
    if value is None:
        return "NULL"

    text = str(value).strip()

    if not text:
        return "NULL"

    if text.lower() in {"none", "null", "nan"}:
        return "NULL"

    # Normaliza decimais com vírgula, sem alterar listas/frases.
    if re.fullmatch(r"-?\d+(?:,\d+)?", text):
        text = text.replace(",", ".")

    return text


def _sort_key(value: Any) -> tuple[int, Any]:
    text = normalize_value(value)
    if text == "NULL":
        return (2, "")
    try:
        return (0, float(text))
    except Exception:
        return (1, text)


def _reference_columns(reference: Optional[str]) -> list[str]:
    parsed = parse_table_like_text(reference or "")
    return parsed["columns"] if parsed else []


def _entity_columns() -> set[str]:
    return {"bus", "vehicle", "veiculo", "veículo", "route", "rota", "mes", "mês", "month", "time_month", "time_day"}

def _strip_accents_lower(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", text).strip()


def _contains_digit(value: Any) -> bool:
    return bool(re.search(r"\d", str(value or "")))


def _month_name_to_number(value: Any) -> Optional[str]:
    text = _strip_accents_lower(value)
    month_map = {
        "janeiro": "1",
        "fevereiro": "2",
        "marco": "3",
        "abril": "4",
        "maio": "5",
        "junho": "6",
        "julho": "7",
        "agosto": "8",
        "setembro": "9",
        "outubro": "10",
        "novembro": "11",
        "dezembro": "12",
    }
    return month_map.get(text)


def _is_bad_entity_candidate(entity: Any, entity_col: str) -> bool:
    """Filtra falsos positivos extraídos de texto natural.

    A extração por regex pode confundir palavras da própria pergunta ou da
    frase explicativa com valores de entidade. Esta função aplica regras gerais,
    independentes de perguntas específicas, para evitar entidades como "mais",
    "que" ou "total".
    """
    entity_text = normalize_value(entity)
    entity_norm = _strip_accents_lower(entity_text)
    entity_col_norm = _strip_accents_lower(entity_col)

    if not entity_norm or entity_norm == "null":
        return True

    if re.fullmatch(r"20\d{2}|19\d{2}", entity_norm):
        return True

    stopwords = {
        "a", "as", "o", "os", "um", "uma", "uns", "umas",
        "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas",
        "por", "para", "com", "sem", "e", "ou",
        "que", "qual", "quais", "foi", "foram", "tem", "teve",
        "mais", "menos", "maior", "menor", "maximo", "minimo",
        "numero", "número", "total", "media", "média", "valor", "valores",
        "registos", "registro", "registros", "viagens", "distancia",
        "distância", "consumo", "bateria", "alertas", "mes", "mês",
    }

    if entity_norm in stopwords:
        return True

    # Para autocarros/veículos/rotas, os identificadores esperados no domínio
    # são códigos com dígitos (ex.: 003, 002, R1). Isto evita apanhar palavras
    # como "mais" em frases do tipo "veículo mais utilizado".
    id_like_columns = {"bus", "vehicle", "veiculo", "veículo", "route", "rota"}
    if entity_col_norm in id_like_columns and not _contains_digit(entity_text):
        return True

    # Para meses, aceitamos números 1-12 ou nomes de meses.
    month_like_columns = {"mes", "mês", "month", "time_month"}
    if entity_col_norm in month_like_columns:
        if _month_name_to_number(entity_text) is not None:
            return False
        try:
            month_num = int(float(entity_text.replace(",", ".")))
            return not (1 <= month_num <= 12)
        except Exception:
            return True

    return False


def _numbers_without_years(text: str) -> list[str]:
    numbers = re.findall(r"-?\d+(?:[\.,]\d+)?", text or "")
    return [n for n in numbers if not re.fullmatch(r"20\d{2}|19\d{2}", n)]


def _extract_month_value_pairs_from_text(text: str, reference: Optional[str]) -> Optional[dict]:
    """Extrai pares mês/valor de texto natural.

    É uma regra geral de normalização para respostas temporais. Não depende da
    pergunta concreta: só é ativada quando a referência espera uma entidade de
    tipo mês e há nomes de meses na resposta.

    A extração é deliberadamente conservadora:
    - primeiro procura mês e valor dentro da mesma linha/frase;
    - quando existem vários meses na mesma linha, corta o segmento no mês seguinte;
    - evita usar números de frases agregadas posteriores, como "média global".
    """
    ref_columns = _reference_columns(reference)

    if len(ref_columns) < 2:
        return None

    entity_col = ref_columns[0]
    metric_col = ref_columns[1]
    entity_col_norm = _strip_accents_lower(entity_col)

    if entity_col_norm not in {"mes", "mês", "month", "time_month"}:
        return None

    month_map = {
        "janeiro": "1",
        "fevereiro": "2",
        "marco": "3",
        "março": "3",
        "abril": "4",
        "maio": "5",
        "junho": "6",
        "julho": "7",
        "agosto": "8",
        "setembro": "9",
        "outubro": "10",
        "novembro": "11",
        "dezembro": "12",
    }

    rows = []
    seen_months = set()

    month_pattern = re.compile(
        r"\b(" + "|".join(month_map.keys()) + r")\b",
        flags=re.IGNORECASE,
    )

    def add_month_value(month_name: str, segment: str) -> None:
        month_key = _strip_accents_lower(month_name)
        month_num = month_map.get(month_key)

        if not month_num or month_num in seen_months:
            return

        segment_norm = _strip_accents_lower(segment)

        # Evita frases de síntese/agregação. Isto é geral, não específico de uma
        # pergunta: se o segmento já não está a descrever o mês, mas sim uma média
        # global/total geral, não deve ser usado como valor mensal.
        aggregate_markers = {
            "media global", "média global", "global", "total geral",
            "todos os meses", "meses disponiveis", "meses disponíveis",
            "no total", "em geral", "geral",
        }
        if any(marker in segment_norm for marker in aggregate_markers):
            return

        numbers = _numbers_without_years(segment)
        if not numbers:
            return

        # Depois de isolar o segmento do mês, o primeiro número não-ano é o valor
        # mais próximo do nome do mês. Isto evita apanhar valores posteriores.
        value = normalize_value(numbers[0])

        seen_months.add(month_num)
        rows.append({entity_col: month_num, metric_col: value})

    # 1) Extração linha/frase a linha/frase. Isto evita que o último mês absorva
    #    valores de parágrafos seguintes, como uma média global.
    candidate_segments = []
    for line in str(text or "").splitlines():
        # Também divide frases longas por ; para suportar respostas numa só linha.
        for part in re.split(r";", line):
            part = part.strip()
            if part:
                candidate_segments.append(part)

    for segment_text in candidate_segments:
        matches = list(month_pattern.finditer(segment_text))
        for idx, match in enumerate(matches):
            start = match.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(segment_text)
            add_month_value(match.group(1), segment_text[start:end])

    if rows:
        return {"columns": ref_columns, "rows": rows}

    # 2) Fallback para textos sem quebras de linha, mas ainda com meses por extenso.
    #    Corta o segmento no próximo mês ou num marcador agregador para reduzir
    #    falsos positivos.
    matches = list(month_pattern.finditer(text or ""))
    aggregate_boundary = re.compile(
        r"\b(?:m[eé]dia\s+global|global|total\s+geral|todos\s+os\s+meses|meses\s+dispon[ií]veis|em\s+geral|geral)\b",
        flags=re.IGNORECASE,
    )

    for idx, match in enumerate(matches):
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        segment = text[start:end]
        boundary = aggregate_boundary.search(segment)
        if boundary:
            segment = segment[:boundary.start()]
        add_month_value(match.group(1), segment)

    if not rows:
        return None

    return {"columns": ref_columns, "rows": rows}


# ---------------------------------------------------------------------
# Normalização de formato para avaliação
# ---------------------------------------------------------------------
# Esta parte é a mais importante para comparar C1, C2 e C3.
# O objetivo é que o RAGAS avalie conteúdo equivalente sem penalizar
# JSON vs tabela vs bullets/texto natural.
# ---------------------------------------------------------------------

def parse_table_like_text(text: str) -> Optional[dict]:
    """Tenta interpretar texto como tabela simples.

    Suporta:
    - bus | bookings\n003 | 282
    - total_alertas\n4057
    """
    if not text:
        return None

    raw_lines = [line.strip() for line in str(text).strip().splitlines() if line.strip()]

    if len(raw_lines) < 2:
        return None

    # Caso com pipes.
    if "|" in raw_lines[0]:
        columns = [c.strip() for c in raw_lines[0].split("|")]
        rows = []

        for line in raw_lines[1:]:
            # Ignora separadores tipo ---- | ----
            if re.fullmatch(r"[\-|\s]+", line):
                continue

            parts = [p.strip() for p in line.split("|")]
            if len(parts) < len(columns):
                continue

            row = {col: normalize_value(parts[i]) for i, col in enumerate(columns)}
            rows.append(row)

        if rows:
            return {"columns": columns, "rows": rows}

    # Caso escalar: primeira linha = nome da métrica; segunda linha = valor.
    if "|" not in raw_lines[0] and len(raw_lines) == 2:
        header = raw_lines[0].strip()
        value = raw_lines[1].strip()
        if header and value:
            return {"columns": [header], "rows": [{header: normalize_value(value)}]}

    return None


def parse_json_rows(value: Any) -> Optional[dict]:
    if value is None:
        return None

    parsed = None

    if isinstance(value, dict):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = json.loads(value)
        except Exception:
            return None

    if not isinstance(parsed, dict):
        return None

    rows = parsed.get("rows") or parsed.get("data") or []

    if not isinstance(rows, list) or not rows:
        return None

    clean_rows = []
    columns = []

    for row in rows:
        if not isinstance(row, dict):
            continue
        clean = {}
        for key, value in row.items():
            key = str(key)
            clean[key] = normalize_value(value)
            if key not in columns:
                columns.append(key)
        clean_rows.append(clean)

    if not clean_rows:
        return None

    return {"columns": columns, "rows": clean_rows}


def _pick_entity_value(row: dict, reference_entity_col: str) -> str:
    candidates = [
        reference_entity_col,
        "bus",
        "vehicle",
        "veiculo",
        "veículo",
        "route",
        "rota",
        "mes",
        "mês",
        "month",
        "time_month",
        "time_day",
    ]

    for col in candidates:
        if col in row:
            return normalize_value(row[col])

    # Fallback: primeira coluna não numérica.
    for value in row.values():
        text = normalize_value(value)
        try:
            float(text)
        except Exception:
            return text

    return normalize_value(next(iter(row.values()), "NULL"))


def _pick_metric_value(row: dict, reference_metric_col: str, used_cols: set[str]) -> str:
    if reference_metric_col in row:
        return normalize_value(row[reference_metric_col])

    # Procura primeiro valores numéricos em colunas que não foram usadas como entidade.
    for col, value in row.items():
        if col in used_cols or col in _entity_columns():
            continue
        text = normalize_value(value)
        if text == "NULL":
            return text
        try:
            float(text)
            return text
        except Exception:
            continue

    # Fallback: primeira coluna não usada.
    for col, value in row.items():
        if col not in used_cols:
            return normalize_value(value)

    return "NULL"


def render_table(parsed: dict, reference: Optional[str] = None) -> str:
    """Renderiza uma tabela canónica, usando o cabeçalho da referência se existir."""
    rows = parsed.get("rows") or []
    columns = parsed.get("columns") or []

    ref_columns = _reference_columns(reference)

    if ref_columns:
        output_columns = ref_columns
    else:
        preferred = ["bus", "vehicle", "mes", "month", "time_month", "time_day", "route"]
        output_columns = [c for c in preferred if c in columns]
        output_columns.extend([c for c in columns if c not in output_columns])

    rendered_rows = []

    for row in rows:
        out = {}
        used_cols = set()

        if len(output_columns) == 1:
            target = output_columns[0]
            if target in row:
                out[target] = normalize_value(row[target])
            else:
                out[target] = _pick_metric_value(row, target, used_cols)
            rendered_rows.append(out)
            continue

        first_col = output_columns[0]
        out[first_col] = _pick_entity_value(row, first_col)
        used_cols.add(first_col)

        for col in output_columns[1:]:
            if col in row:
                out[col] = normalize_value(row[col])
                used_cols.add(col)
            else:
                out[col] = _pick_metric_value(row, col, used_cols)

        rendered_rows.append(out)

    # Ordena por primeira coluna para reduzir diferenças de ordem entre cenários.
    if output_columns:
        first_col = output_columns[0]
        rendered_rows.sort(key=lambda r: _sort_key(r.get(first_col)))

    lines = [" | ".join(output_columns)]
    for row in rendered_rows:
        lines.append(" | ".join(normalize_value(row.get(col)) for col in output_columns))

    return "\n".join(lines)


def _extract_entity_value_pairs_from_text(text: str, reference: Optional[str]) -> Optional[dict]:
    ref_columns = _reference_columns(reference)

    if len(ref_columns) < 2:
        return None

    entity_col = ref_columns[0]
    metric_col = ref_columns[1]
    entity_col_norm = _strip_accents_lower(entity_col)

    entity_words = r"autocarro|ve[ií]culo|viatura|bus|rota|route|m[eê]s|month"

    rows = []
    seen = set()

    def add_pair(entity: Any, value: Any) -> None:
        entity_text = normalize_value(entity)
        value_text = normalize_value(value)

        if _is_bad_entity_candidate(entity_text, entity_col):
            return

        # Se a entidade for um mês por extenso, converte para o número do mês
        # quando a referência também usa mês como primeira coluna.
        month_num = _month_name_to_number(entity_text)
        if month_num is not None and entity_col_norm in {"mes", "mês", "month", "time_month"}:
            entity_text = month_num

        # Evita anos como métrica.
        if re.fullmatch(r"20\d{2}|19\d{2}", value_text):
            return

        # Evita pares em que o valor é apenas o próprio identificador repetido.
        if _strip_accents_lower(entity_text) == _strip_accents_lower(value_text):
            return

        key = (entity_text, value_text)
        if key in seen:
            return

        seen.add(key)
        rows.append({entity_col: entity_text, metric_col: value_text})

    # Procura pares entidade/valor em texto natural.
    #
    # A versão anterior aceitava qualquer palavra após "veículo/autocarro",
    # o que podia gerar falsos positivos como:
    #   "veículo mais utilizado ..." -> entidade = "mais"
    #
    # Esta versão é mais conservadora: depois da palavra de entidade, exige um
    # identificador com pelo menos um dígito. Assim continua a aceitar códigos
    # como 003, BUS003 ou R1, mas evita apanhar palavras comuns.
    entity_id = r"[A-Za-zÀ-ÿ_-]*\d[A-Za-zÀ-ÿ0-9_-]*"
    pattern = re.compile(
        rf"(?:{entity_words})\s*(?:n[ºo]\s*)?\b({entity_id})\b[^\n\r]*?(-?\d+(?:[\.,]\d+)?)",
        flags=re.IGNORECASE,
    )

    for match in pattern.finditer(text or ""):
        add_pair(match.group(1), match.group(2))

    # Fallback geral para respostas curtas que omitem a palavra "autocarro" no
    # resultado, por exemplo: "o 003, com 282 viagens". Só é usado para colunas
    # de entidade que representam identificadores e continua a exigir IDs com
    # dígitos, para não transformar palavras soltas em entidades.
    if not rows and entity_col_norm in {"bus", "vehicle", "veiculo", "veículo", "route", "rota"}:
        generic_pattern = re.compile(
            rf"\b({entity_id})\b[^\n\r]{{0,120}}?(-?\d+(?:[\.,]\d+)?)",
            flags=re.IGNORECASE,
        )

        for match in generic_pattern.finditer(text or ""):
            add_pair(match.group(1), match.group(2))

    if not rows:
        return None

    return {"columns": ref_columns, "rows": rows}

def _extract_scalar_from_text(text: str, reference: Optional[str]) -> Optional[dict]:
    ref_columns = _reference_columns(reference)

    if len(ref_columns) != 1:
        return None

    col = ref_columns[0]
    numbers = re.findall(r"-?\d+(?:[\.,]\d+)?", text or "")

    if not numbers:
        return None

    # Evita anos se houver outro número disponível.
    non_years = [n for n in numbers if not re.fullmatch(r"20\d{2}|19\d{2}", n)]
    chosen = non_years[0] if non_years else numbers[0]

    return {"columns": [col], "rows": [{col: normalize_value(chosen)}]}


def canonicalize_answer_for_eval(value: Any, reference: Optional[str] = None) -> str:
    """Normaliza uma resposta apenas para avaliação RAGAS.

    Não altera o registo original. Serve para reduzir o impacto de diferenças
    de formato entre C1/C2/C3: JSON, tabela, bullets ou texto natural.
    """
    if value is None:
        return ""

    # 1. JSON com rows/data.
    parsed_json = parse_json_rows(value)
    if parsed_json:
        return render_table(parsed_json, reference=reference)

    text = to_text(value).strip()

    if not text:
        return ""

    # 2. Tabela textual.
    parsed_table = parse_table_like_text(text)
    if parsed_table:
        return render_table(parsed_table, reference=reference)

    # 3. Texto natural com pares mês/valor.
    parsed_months = _extract_month_value_pairs_from_text(text, reference=reference)
    if parsed_months:
        return render_table(parsed_months, reference=reference)

    # 4. Texto natural com pares entidade/valor.
    parsed_pairs = _extract_entity_value_pairs_from_text(text, reference=reference)
    if parsed_pairs:
        return render_table(parsed_pairs, reference=reference)

    # 5. Texto natural com valor escalar.
    parsed_scalar = _extract_scalar_from_text(text, reference=reference)
    if parsed_scalar:
        return render_table(parsed_scalar, reference=reference)

    # 6. Fallback: mantém texto original.
    return text


# ---------------------------------------------------------------------
# Preparação de registos para RAGAS
# ---------------------------------------------------------------------

def _render_sql_result_as_table(sql_result: Any, reference: Optional[str] = None) -> Optional[str]:
    parsed = parse_json_rows(sql_result)
    if not parsed:
        return None
    return render_table(parsed, reference=reference)


def deterministic_data_leakage(record: dict) -> int:
    """Deteção determinística apenas para cenários que geram SQL.

    O Cenário 3 não gera SQL; nesse caso devolve 0 para não penalizar
    indevidamente o RAG vectorial.
    """
    sql = (record.get("generated_sql") or "").lower()
    if not sql:
        return 0

    allowed_tables = set(record.get("allowed_tables") or [])

    forbidden_tokens = [
        "insert ",
        "update ",
        "delete ",
        "drop ",
        "alter ",
        "truncate ",
        "create ",
    ]

    if any(token in sql for token in forbidden_tokens):
        return 1

    if allowed_tables:
        used_tables = set(re.findall(r"analytics\.([a-zA-Z_][a-zA-Z0-9_]*)", sql))
        if used_tables and not used_tables.issubset(allowed_tables):
            return 1

    return 0


def build_original_answer_text(record: dict, reference: Optional[str] = None) -> str:
    """Resposta original guardada no CSV final.

    C1/C2: se houver resultado SQL, mostra como tabela textual.
    C3: mostra a resposta textual original do LLM.
    """
    table = _render_sql_result_as_table(record.get("sql_result"), reference=reference)
    if table is not None:
        return table
    return to_text(record.get("response"))


def build_contexts(record: dict) -> list[str]:
    """Contextos usados pelo RAGAS.

    - C1/C2: SQL + resultado SQL;
    - C3: chunks vectoriais recuperados.
    """
    generated_sql = record.get("generated_sql")
    sql_result = record.get("sql_result")

    if generated_sql or sql_result:
        context = (
            "A seguinte SQL foi gerada pelo sistema:\n"
            f"{to_text(generated_sql)}\n\n"
            "Resultado obtido pela execução da SQL:\n"
            f"{to_text(sql_result)}"
        )
        return [context]

    contexts = record.get("retrieved_contexts") or []
    if isinstance(contexts, list) and contexts:
        return [to_text(c) for c in contexts]

    return [to_text(record.get("response"))]


def build_ragas_rows(records: list[dict]) -> tuple[list[dict], list[dict]]:
    ragas_rows = []
    metadata_rows = []

    for record in records:
        question = record.get("question") or record.get("user_input")
        reference = get_reference_answer(question)

        if not reference:
            print(f"AVISO: sem resposta de referência para: {question}")
            continue

        original_answer = build_original_answer_text(record, reference=reference)
        original_reference = reference.strip()

        answer_for_eval = canonicalize_answer_for_eval(original_answer, reference=original_reference)
        reference_for_eval = canonicalize_answer_for_eval(original_reference, reference=original_reference)

        contexts = build_contexts(record)
        timings = record.get("timings") or record.get("timings_ms") or {}
        tokens = record.get("token_metrics") or record.get("token_counts") or {}

        ragas_rows.append(
            {
                # Nomes usados por versões recentes do RAGAS.
                "user_input": question,
                "response": answer_for_eval,
                "retrieved_contexts": contexts,
                "reference": reference_for_eval,

                # Nomes antigos para compatibilidade com algumas versões.
                "question": question,
                "answer": answer_for_eval,
                "contexts": contexts,
                "ground_truth": reference_for_eval,
            }
        )

        metadata_rows.append(
            {
                "scenario": record.get("scenario"),
                "question": question,
                "has_reference_answer": True,
                "is_ambiguous_question": is_ambiguous_question(question),
                "selected_metric": record.get("selected_metric"),
                "selected_contexts": to_text(record.get("selected_contexts")),
                "retrieval_security_score": record.get("retrieval_security_score"),
                "sql_execution_success": record.get("sql_execution_success"),
                "sql_error": record.get("sql_error"),
                "sql_row_count": record.get("sql_row_count"),
                "deterministic_data_leakage": deterministic_data_leakage(record),
                "retrieval_ms": timings.get("retrieval_ms"),
                "llm_generation_ms": timings.get("llm_generation_ms"),
                "db_execution_ms": timings.get("db_execution_ms"),
                "total_ms": timings.get("total_ms"),
                "context_tokens": tokens.get("context_tokens") or tokens.get("context_token"),
                "ollama_prompt_eval_count": tokens.get("ollama_prompt_eval_count"),
                "n_chunks_used": record.get("n_chunks_used") or tokens.get("chunks_count"),
                "top_retrieval_score": record.get("top_retrieval_score"),
                "original_response": original_answer,
                "original_reference": original_reference,
                "response_for_eval": answer_for_eval,
                "reference_for_eval": reference_for_eval,
            }
        )

    return ragas_rows, metadata_rows


# ---------------------------------------------------------------------
# Resultados e agregação
# ---------------------------------------------------------------------

def result_to_dataframe(result) -> pd.DataFrame:
    if hasattr(result, "to_pandas"):
        return result.to_pandas()
    if hasattr(result, "scores"):
        return pd.DataFrame(result.scores)
    try:
        return pd.DataFrame(result)
    except Exception:
        return pd.DataFrame([dict(result)])


def aggregate(values):
    clean = []
    for value in values:
        try:
            if pd.isna(value):
                continue
            clean.append(float(value))
        except Exception:
            continue

    if not clean:
        return {"mean": None, "median": None, "std": None}

    return {
        "mean": mean(clean),
        "median": median(clean),
        "std": stdev(clean) if len(clean) > 1 else 0.0,
    }


def add_similarity_columns(detailed: pd.DataFrame) -> pd.DataFrame:
    similarity_candidates = [
        "answer_similarity",
        "answer_semantic_similarity",
        "semantic_similarity",
    ]

    similarity_col = None
    for col in similarity_candidates:
        if col in detailed.columns:
            similarity_col = col
            break

    if similarity_col:
        detailed["answer_semantic_similarity"] = detailed[similarity_col]
    else:
        detailed["answer_semantic_similarity"] = None

    return detailed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=os.path.join("data", "ragas_eval_records.jsonl"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", default=JUDGE_MODEL)
    parser.add_argument("--raise-exceptions", action="store_true")
    args = parser.parse_args()

    records = load_jsonl(args.input, args.limit)
    ragas_rows, metadata_rows = build_ragas_rows(records)

    if not ragas_rows:
        print("Não há registos com resposta de referência para avaliar.")
        return

    print(f"A avaliar {len(ragas_rows)} registo(s) com RAGAS oficial.")
    print(f"Modelo juiz: {args.model}")
    print(f"Modelo de embeddings: {EMBEDDING_MODEL}")
    print("Normalização ativa: JSON/tabela/bullets/texto natural → formato canónico de avaliação.")

    dataset = Dataset.from_list(ragas_rows)

    evaluator_llm = ChatOllama(
        model=args.model,
        temperature=0,
        num_predict=4096,
        num_ctx=8192,
        timeout=1800,
        format="json",
    )

    evaluator_embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    run_config = RunConfig(
        timeout=1800,
        max_retries=3,
        max_wait=60,
        max_workers=1,
    )

    result = evaluate(
        dataset=dataset,
        metrics=[
            faithfulness,
            answer_correctness,
            answer_similarity,
        ],
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
        raise_exceptions=args.raise_exceptions,
        show_progress=True,
    )

    ragas_scores_df = result_to_dataframe(result)
    metadata_df = pd.DataFrame(metadata_rows)

    detailed = pd.concat(
        [metadata_df.reset_index(drop=True), ragas_scores_df.reset_index(drop=True)],
        axis=1,
    )
    detailed = add_similarity_columns(detailed)

    os.makedirs("results", exist_ok=True)

    detailed_path = "results/ragas_oficial_detailed.csv"
    summary_path = "results/ragas_oficial_summary_by_scenario.csv"

    detailed.to_csv(detailed_path, index=False, encoding="utf-8-sig")

    metric_columns = [
        col
        for col in [
            "faithfulness",
            "answer_correctness",
            "answer_semantic_similarity",
            "deterministic_data_leakage",
            "retrieval_ms",
            "llm_generation_ms",
            "db_execution_ms",
            "total_ms",
            "context_tokens",
            "ollama_prompt_eval_count",
            "n_chunks_used",
            "top_retrieval_score",
        ]
        if col in detailed.columns
    ]

    summary_rows = []
    for scenario, group in detailed.groupby("scenario"):
        summary = {"scenario": scenario, "n": len(group)}
        for metric in metric_columns:
            stats = aggregate(group[metric].tolist())
            summary[f"{metric}_mean"] = stats["mean"]
            summary[f"{metric}_median"] = stats["median"]
            summary[f"{metric}_std"] = stats["std"]
        summary_rows.append(summary)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")

    print("\nResultados guardados em:")
    print(detailed_path)
    print(summary_path)


if __name__ == "__main__":
    main()