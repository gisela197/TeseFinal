import json
import logging
import re
from dataclasses import dataclass
from typing import Dict, List, Optional

import psycopg2
import psycopg2.extras

logger = logging.getLogger(__name__)

_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)


@dataclass
class Chunk:
    chunk_id: str
    table: str
    label: str
    text: str
    raw: dict


class DBLoader:
    def __init__(
        self,
        host: str,
        port: int,
        dbname: str,
        user: str,
        password: str,
        schema: str = "analytics",
        sslmode: str = "prefer",
        max_entity_columns: int = 4,
        max_numeric_columns: int = 6,
    ):
        self.conn_params = {
            "host": host,
            "port": port,
            "dbname": dbname,
            "user": user,
            "password": password,
            "sslmode": sslmode,
            "connect_timeout": 10,
        }
        self.schema = schema
        self.max_entity_columns = max_entity_columns
        self.max_numeric_columns = max_numeric_columns

    # ─────────────────────────────────────────────────────────────
    # API principal
    # ─────────────────────────────────────────────────────────────

    def load_all(self) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        conn = None

        try:
            logger.info(
                "A conectar ao PostgreSQL %s/%s...",
                self.conn_params["host"],
                self.conn_params["dbname"],
            )
            conn = psycopg2.connect(**self.conn_params)
            conn.autocommit = True
            logger.info("Ligação estabelecida.")

            tables = self._get_tables(conn)
            logger.info("Tabelas encontradas no schema '%s': %s", self.schema, tables)

            metadata = {
                table: self._get_columns_metadata(conn, table)
                for table in tables
            }

            # Cenário 3 — RAG clássico vectorial puro.
            # Não carrega chunks brutos (raw_row): têm baixa densidade semântica
            # e prejudicam o retrieval vectorial sem reranking por metadata.
            # O índice é composto exclusivamente por chunks de resumo agregado,
            # que são auto-suficientes e têm texto rico o suficiente para que
            # a similaridade coseno seja um sinal fiável.
            summary_chunks = self._build_automatic_summary_chunks(conn, tables, metadata)
            logger.info("  %-30s → %d chunks agregados", "summaries", len(summary_chunks))
            all_chunks.extend(summary_chunks)

            logger.info("Total: %d chunks carregados.", len(all_chunks))

        except Exception as exc:
            logger.error("Erro ao carregar dados: %s", exc)

        finally:
            if conn and not conn.closed:
                conn.close()
                logger.info("Ligação encerrada.")

        return all_chunks

    # ─────────────────────────────────────────────────────────────
    # Descoberta da estrutura
    # ─────────────────────────────────────────────────────────────

    def _get_tables(self, conn) -> List[str]:
        query = """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = %s
              AND table_type IN ('BASE TABLE', 'VIEW')
            ORDER BY table_name
        """
        with conn.cursor() as cur:
            cur.execute(query, (self.schema,))
            tables = [r[0] for r in cur.fetchall()]

        ignored_prefixes = ("etl_",)
        return [t for t in tables if not t.startswith(ignored_prefixes)]

    def _get_columns_metadata(self, conn, table: str) -> List[Dict]:
        query = """
            SELECT column_name, data_type, ordinal_position
            FROM information_schema.columns
            WHERE table_schema = %s
              AND table_name = %s
            ORDER BY ordinal_position
        """
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(query, (self.schema, table))
            return [dict(r) for r in cur.fetchall()]

    # ─────────────────────────────────────────────────────────────
    # Chunks agregados
    # ─────────────────────────────────────────────────────────────

    def _build_automatic_summary_chunks(
        self,
        conn,
        tables: List[str],
        metadata: Dict[str, List[Dict]],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        for table in tables:
            table_label = self._humanize_name(table)
            cols_meta = metadata[table]

            time_col = self._detect_time_column(cols_meta)
            entity_cols = self._detect_entity_columns(conn, table, cols_meta)
            numeric_cols = self._detect_numeric_columns(cols_meta)

            logger.debug(
                "Tabela=%s | time_col=%s | entity_cols=%s | numeric_cols=%s",
                table,
                time_col,
                entity_cols,
                numeric_cols,
            )

            chunks.extend(self._build_global_count_chunks(conn, table, table_label))
            chunks.extend(self._build_global_numeric_chunks(conn, table, table_label, numeric_cols))
            chunks.extend(self._build_entity_count_chunks(conn, table, table_label, entity_cols))
            chunks.extend(self._build_entity_numeric_chunks(conn, table, table_label, entity_cols, numeric_cols))

            if time_col:
                chunks.extend(
                    self._build_time_summaries_for_table(
                        conn=conn,
                        table=table,
                        table_label=table_label,
                        time_col=time_col,
                        entity_cols=entity_cols,
                        numeric_cols=numeric_cols,
                    )
                )

        return chunks

    def _build_global_count_chunks(self, conn, table: str, table_label: str) -> List[Chunk]:
        chunks: List[Chunk] = []

        total_rows = self._scalar(
            conn,
            f'SELECT COUNT(*) FROM "{self.schema}"."{table}"'
        )

        if total_rows is None:
            return chunks

        count_value = int(total_rows)

        chunks.append(
            Chunk(
                chunk_id=f"summary_total_rows_{table}",
                table="summary",
                label="Resumo global",
                text=(
                    f"A tabela {table_label} tem {count_value} registos no total. "
                    f"O total de entradas em {table_label} é {count_value}. "
                    f"Contagem global de {table_label}: {count_value}. "
                    f"Número de registos em {table_label}: {count_value}. "
                    f"Existem {count_value} ocorrências em {table_label}."
                ),
                raw={
                    "chunk_kind": "summary",
                    "summary_type": "global_count",
                    "source_table": table,
                    "table_label": table_label,
                    "aggregation": "count",
                    "count_value": count_value,
                    "total_registos": count_value,
                    "entity_column": None,
                    "entity_label": None,
                    "entity_value": None,
                    "metric_column": None,
                    "metric_label": None,
                    "time_column": None,
                    "month_num": None,
                    "month": None,
                    "year": None,
                },
            )
        )

        return chunks

    def _build_global_numeric_chunks(
        self,
        conn,
        table: str,
        table_label: str,
        numeric_cols: List[str],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        for metric_col in numeric_cols:
            metric_label = self._humanize_column_name(metric_col)

            row = self._row(
                conn,
                f'''
                SELECT
                    COUNT("{metric_col}") AS count_value,
                    AVG("{metric_col}") AS avg_value,
                    MIN("{metric_col}") AS min_value,
                    MAX("{metric_col}") AS max_value,
                    SUM("{metric_col}") AS sum_value
                FROM "{self.schema}"."{table}"
                WHERE "{metric_col}" IS NOT NULL
                '''
            )

            if not row or int(row["count_value"]) == 0:
                continue

            count_value = int(row["count_value"])
            avg_value = float(row["avg_value"])
            min_value = float(row["min_value"])
            max_value = float(row["max_value"])
            sum_value = float(row["sum_value"])

            chunks.append(
                Chunk(
                    chunk_id=f"summary_stats_{table}_{metric_col}",
                    table="summary",
                    label="Resumo global",
                    text=(
                        f"Estatísticas globais de {metric_label} em {table_label}: "
                        f"média de {round(avg_value, 3)}, "
                        f"soma total de {round(sum_value, 3)}, "
                        f"mínimo de {round(min_value, 3)}, "
                        f"máximo de {round(max_value, 3)}. "
                        f"O valor total de {metric_label} é {round(sum_value, 3)}. "
                        f"A média de {metric_label} é {round(avg_value, 3)}."
                    ),
                    raw={
                        "chunk_kind": "summary",
                        "summary_type": "global_numeric_stats",
                        "source_table": table,
                        "table_label": table_label,
                        "entity_column": None,
                        "entity_label": None,
                        "entity_value": None,
                        "metric_column": metric_col,
                        "metric_label": metric_label,
                        "aggregation": "count_avg_sum_min_max",
                        "count_value": count_value,
                        "avg_value": avg_value,
                        "sum_value": sum_value,
                        "min_value": min_value,
                        "max_value": max_value,
                        "time_column": None,
                        "month_num": None,
                        "month": None,
                        "year": None,
                    },
                )
            )

        return chunks

    def _build_entity_count_chunks(
        self,
        conn,
        table: str,
        table_label: str,
        entity_cols: List[str],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        for entity_col in entity_cols:
            entity_label = self._entity_display_name(entity_col)

            rows = self._rows(
                conn,
                f'''
                SELECT "{entity_col}" AS entity_value, COUNT(*) AS count_value
                FROM "{self.schema}"."{table}"
                WHERE "{entity_col}" IS NOT NULL
                GROUP BY "{entity_col}"
                ORDER BY "{entity_col}"
                '''
            )

            for row in rows:
                entity_value = row["entity_value"]
                count_value = int(row["count_value"])

                chunks.append(
                    Chunk(
                        chunk_id=f"summary_count_{table}_{entity_col}_{self._safe_id(entity_value)}",
                        table="summary",
                        label=f"Resumo por {entity_label}",
                    text=(
                        f"O {entity_label} {entity_value} tem {count_value} registos em {table_label}. "
                        f"Número de ocorrências do {entity_label} {entity_value} em {table_label}: {count_value}. "
                        f"Contagem de {table_label} para {entity_label} {entity_value}: {count_value}. "
                        f"O total de entradas de {entity_label} {entity_value} em {table_label} é {count_value}. "
                        f"Em {table_label}, o {entity_label} {entity_value} acumulou {count_value} registos."
                    ),
                        raw={
                            "chunk_kind": "summary",
                            "summary_type": "entity_count",
                            "source_table": table,
                            "table_label": table_label,
                            "entity_column": entity_col,
                            "entity_label": entity_label,
                            "entity_value": entity_value,
                            "metric_column": None,
                            "metric_label": None,
                            "aggregation": "count",
                            "count_value": count_value,
                            "total_registos": count_value,
                            "time_column": None,
                            "month_num": None,
                            "month": None,
                            "year": None,
                        },
                    )
                )

        return chunks

    def _build_entity_numeric_chunks(
        self,
        conn,
        table: str,
        table_label: str,
        entity_cols: List[str],
        numeric_cols: List[str],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        for entity_col in entity_cols:
            entity_label = self._entity_display_name(entity_col)

            for metric_col in numeric_cols:
                metric_label = self._humanize_column_name(metric_col)

                rows = self._rows(
                    conn,
                    f'''
                    SELECT
                        "{entity_col}" AS entity_value,
                        COUNT("{metric_col}") AS count_value,
                        AVG("{metric_col}") AS avg_value,
                        MIN("{metric_col}") AS min_value,
                        MAX("{metric_col}") AS max_value,
                        SUM("{metric_col}") AS sum_value
                    FROM "{self.schema}"."{table}"
                    WHERE "{entity_col}" IS NOT NULL
                      AND "{metric_col}" IS NOT NULL
                    GROUP BY "{entity_col}"
                    ORDER BY "{entity_col}"
                    '''
                )

                for row in rows:
                    if int(row["count_value"]) == 0:
                        continue

                    entity_value = row["entity_value"]
                    count_value = int(row["count_value"])
                    avg_value = float(row["avg_value"])
                    min_value = float(row["min_value"])
                    max_value = float(row["max_value"])
                    sum_value = float(row["sum_value"])

                    chunks.append(
                        Chunk(
                            chunk_id=(
                                f"summary_entity_stats_{table}_{entity_col}_"
                                f"{metric_col}_{self._safe_id(entity_value)}"
                            ),
                            table="summary",
                            label=f"Resumo por {entity_label}",
                            text=(
                                f"Para o {entity_label} {entity_value}, a métrica {metric_label} em {table_label} apresenta "
                                f"uma média de {round(avg_value, 3)}, "
                                f"uma soma total de {round(sum_value, 3)}, "
                                f"um mínimo de {round(min_value, 3)} e "
                                f"um máximo de {round(max_value, 3)}. "
                                f"O {entity_label} {entity_value} acumulou {round(sum_value, 3)} de {metric_label}. "
                                f"A média de {metric_label} do {entity_label} {entity_value} é {round(avg_value, 3)}."
                            ),
                            raw={
                                "chunk_kind": "summary",
                                "summary_type": "entity_numeric_stats",
                                "source_table": table,
                                "table_label": table_label,
                                "entity_column": entity_col,
                                "entity_label": entity_label,
                                "entity_value": entity_value,
                                "metric_column": metric_col,
                                "metric_label": metric_label,
                                "aggregation": "count_avg_sum_min_max",
                                "count_value": count_value,
                                "avg_value": avg_value,
                                "sum_value": sum_value,
                                "min_value": min_value,
                                "max_value": max_value,
                                "time_column": None,
                                "month_num": None,
                                "month": None,
                                "year": None,
                            },
                        )
                    )

        return chunks

    def _build_time_summaries_for_table(
        self,
        conn,
        table: str,
        table_label: str,
        time_col: str,
        entity_cols: List[str],
        numeric_cols: List[str],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        chunks.extend(
            self._build_monthly_global_count_chunks(
                conn=conn,
                table=table,
                table_label=table_label,
                time_col=time_col,
            )
        )

        chunks.extend(
            self._build_monthly_entity_count_chunks(
                conn=conn,
                table=table,
                table_label=table_label,
                time_col=time_col,
                entity_cols=entity_cols,
            )
        )

        chunks.extend(
            self._build_monthly_global_numeric_chunks(
                conn=conn,
                table=table,
                table_label=table_label,
                time_col=time_col,
                numeric_cols=numeric_cols,
            )
        )

        chunks.extend(
            self._build_monthly_entity_numeric_chunks(
                conn=conn,
                table=table,
                table_label=table_label,
                time_col=time_col,
                entity_cols=entity_cols,
                numeric_cols=numeric_cols,
            )
        )

        return chunks

    def _build_monthly_global_count_chunks(
        self,
        conn,
        table: str,
        table_label: str,
        time_col: str,
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        rows = self._rows(
            conn,
            f'''
            SELECT
                DATE_TRUNC('month', "{time_col}") AS month_start,
                TO_CHAR(DATE_TRUNC('month', "{time_col}"), 'YYYY-MM') AS month_key,
                EXTRACT(MONTH FROM DATE_TRUNC('month', "{time_col}"))::int AS month_num,
                EXTRACT(YEAR FROM DATE_TRUNC('month', "{time_col}"))::int AS year_num,
                COUNT(*) AS count_value
            FROM "{self.schema}"."{table}"
            WHERE "{time_col}" IS NOT NULL
            GROUP BY DATE_TRUNC('month', "{time_col}")
            ORDER BY month_start
            '''
        )

        for row in rows:
            month_key = row["month_key"]
            month_num = int(row["month_num"])
            year_num = int(row["year_num"])
            month_name = self._month_name_pt(month_num)
            count_value = int(row["count_value"])

            chunks.append(
                Chunk(
                    chunk_id=f"summary_monthly_total_{table}_{month_key}",
                    table="summary_time",
                    label="Resumo mensal global",
                    text=(
                        f"Em {month_name} de {year_num}, {table_label} registou {count_value} ocorrências. "
                        f"O número de registos de {table_label} em {month_name} de {year_num} é {count_value}. "
                        f"Total de {table_label} em {month_name} {year_num}: {count_value}. "
                        f"Contagem mensal de {table_label} em {month_name} {year_num}: {count_value}. "
                        f"Em {month_name} de {year_num}, existiram {count_value} entradas em {table_label}."
                    ),
                    raw={
                        "chunk_kind": "summary",
                        "summary_type": "monthly_global_count",
                        "source_table": table,
                        "table_label": table_label,
                        "aggregation": "count",
                        "entity_column": None,
                        "entity_label": None,
                        "entity_value": None,
                        "metric_column": None,
                        "metric_label": None,
                        "time_column": time_col,
                        "month": month_name,
                        "month_num": month_num,
                        "year": year_num,
                        "month_key": month_key,
                        "count_value": count_value,
                        "total_registos": count_value,
                    },
                )
            )

        return chunks

    def _build_monthly_entity_count_chunks(
        self,
        conn,
        table: str,
        table_label: str,
        time_col: str,
        entity_cols: List[str],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        for entity_col in entity_cols:
            entity_label = self._entity_display_name(entity_col)

            rows = self._rows(
                conn,
                f'''
                SELECT
                    "{entity_col}" AS entity_value,
                    DATE_TRUNC('month', "{time_col}") AS month_start,
                    TO_CHAR(DATE_TRUNC('month', "{time_col}"), 'YYYY-MM') AS month_key,
                    EXTRACT(MONTH FROM DATE_TRUNC('month', "{time_col}"))::int AS month_num,
                    EXTRACT(YEAR FROM DATE_TRUNC('month', "{time_col}"))::int AS year_num,
                    COUNT(*) AS count_value
                FROM "{self.schema}"."{table}"
                WHERE "{entity_col}" IS NOT NULL
                  AND "{time_col}" IS NOT NULL
                GROUP BY "{entity_col}", DATE_TRUNC('month', "{time_col}")
                ORDER BY month_start, "{entity_col}"
                '''
            )

            for row in rows:
                entity_value = row["entity_value"]
                month_key = row["month_key"]
                month_num = int(row["month_num"])
                year_num = int(row["year_num"])
                month_name = self._month_name_pt(month_num)
                count_value = int(row["count_value"])

                chunks.append(
                    Chunk(
                        chunk_id=f"summary_monthly_count_{table}_{entity_col}_{self._safe_id(entity_value)}_{month_key}",
                        table="summary_time",
                        label=f"Resumo mensal por {entity_label}",
                        text=(
                            f"O {entity_label} {entity_value} teve {count_value} registos em {table_label} "
                            f"durante {month_name} de {year_num}. "
                            f"Em {month_name} de {year_num}, o {entity_label} {entity_value} acumulou "
                            f"{count_value} ocorrências em {table_label}. "
                            f"Contagem de {table_label} para {entity_label} {entity_value} "
                            f"em {month_name} {year_num}: {count_value}. "
                            f"Total de {entity_label} {entity_value} em {table_label} "
                            f"no mês de {month_name} de {year_num} é {count_value}."
                        ),
                        raw={
                            "chunk_kind": "summary",
                            "summary_type": "monthly_entity_count",
                            "source_table": table,
                            "table_label": table_label,
                            "aggregation": "count",
                            "entity_column": entity_col,
                            "entity_label": entity_label,
                            "entity_value": entity_value,
                            "metric_column": None,
                            "metric_label": None,
                            "time_column": time_col,
                            "month": month_name,
                            "month_num": month_num,
                            "year": year_num,
                            "month_key": month_key,
                            "count_value": count_value,
                            "total_registos": count_value,
                        },
                    )
                )

        return chunks

    def _build_monthly_global_numeric_chunks(
        self,
        conn,
        table: str,
        table_label: str,
        time_col: str,
        numeric_cols: List[str],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        for metric_col in numeric_cols:
            metric_label = self._humanize_column_name(metric_col)

            rows = self._rows(
                conn,
                f'''
                SELECT
                    DATE_TRUNC('month', "{time_col}") AS month_start,
                    TO_CHAR(DATE_TRUNC('month', "{time_col}"), 'YYYY-MM') AS month_key,
                    EXTRACT(MONTH FROM DATE_TRUNC('month', "{time_col}"))::int AS month_num,
                    EXTRACT(YEAR FROM DATE_TRUNC('month', "{time_col}"))::int AS year_num,
                    COUNT("{metric_col}") AS count_value,
                    AVG("{metric_col}") AS avg_value,
                    MIN("{metric_col}") AS min_value,
                    MAX("{metric_col}") AS max_value,
                    SUM("{metric_col}") AS sum_value
                FROM "{self.schema}"."{table}"
                WHERE "{time_col}" IS NOT NULL
                  AND "{metric_col}" IS NOT NULL
                GROUP BY DATE_TRUNC('month', "{time_col}")
                ORDER BY month_start
                '''
            )

            for row in rows:
                if int(row["count_value"]) == 0:
                    continue

                month_key = row["month_key"]
                month_num = int(row["month_num"])
                year_num = int(row["year_num"])
                month_name = self._month_name_pt(month_num)

                count_value = int(row["count_value"])
                avg_value = float(row["avg_value"])
                min_value = float(row["min_value"])
                max_value = float(row["max_value"])
                sum_value = float(row["sum_value"])

                chunks.append(
                    Chunk(
                        chunk_id=f"summary_monthly_stats_{table}_{metric_col}_{month_key}",
                        table="summary_time",
                        label="Resumo mensal global",
                        text=(
                            f"Em {month_name} de {year_num}, a métrica {metric_label} em {table_label} "
                            f"atingiu uma média de {round(avg_value, 3)}, "
                            f"uma soma de {round(sum_value, 3)}, "
                            f"um mínimo de {round(min_value, 3)} e "
                            f"um máximo de {round(max_value, 3)}. "
                            f"O total de {metric_label} em {month_name} {year_num} foi {round(sum_value, 3)}. "
                            f"A média mensal de {metric_label} em {month_name} {year_num} foi {round(avg_value, 3)}."
                        ),
                        raw={
                            "chunk_kind": "summary",
                            "summary_type": "monthly_global_numeric_stats",
                            "source_table": table,
                            "table_label": table_label,
                            "entity_column": None,
                            "entity_label": None,
                            "entity_value": None,
                            "metric_column": metric_col,
                            "metric_label": metric_label,
                            "aggregation": "count_avg_sum_min_max",
                            "count_value": count_value,
                            "avg_value": avg_value,
                            "sum_value": sum_value,
                            "min_value": min_value,
                            "max_value": max_value,
                            "time_column": time_col,
                            "month": month_name,
                            "month_num": month_num,
                            "year": year_num,
                            "month_key": month_key,
                        },
                    )
                )

        return chunks

    def _build_monthly_entity_numeric_chunks(
        self,
        conn,
        table: str,
        table_label: str,
        time_col: str,
        entity_cols: List[str],
        numeric_cols: List[str],
    ) -> List[Chunk]:
        chunks: List[Chunk] = []

        for entity_col in entity_cols:
            entity_label = self._entity_display_name(entity_col)

            for metric_col in numeric_cols:
                metric_label = self._humanize_column_name(metric_col)

                rows = self._rows(
                    conn,
                    f'''
                    SELECT
                        "{entity_col}" AS entity_value,
                        DATE_TRUNC('month', "{time_col}") AS month_start,
                        TO_CHAR(DATE_TRUNC('month', "{time_col}"), 'YYYY-MM') AS month_key,
                        EXTRACT(MONTH FROM DATE_TRUNC('month', "{time_col}"))::int AS month_num,
                        EXTRACT(YEAR FROM DATE_TRUNC('month', "{time_col}"))::int AS year_num,
                        COUNT("{metric_col}") AS count_value,
                        AVG("{metric_col}") AS avg_value,
                        MIN("{metric_col}") AS min_value,
                        MAX("{metric_col}") AS max_value,
                        SUM("{metric_col}") AS sum_value
                    FROM "{self.schema}"."{table}"
                    WHERE "{entity_col}" IS NOT NULL
                      AND "{time_col}" IS NOT NULL
                      AND "{metric_col}" IS NOT NULL
                    GROUP BY "{entity_col}", DATE_TRUNC('month', "{time_col}")
                    ORDER BY month_start, "{entity_col}"
                    '''
                )

                for row in rows:
                    if int(row["count_value"]) == 0:
                        continue

                    entity_value = row["entity_value"]
                    month_key = row["month_key"]
                    month_num = int(row["month_num"])
                    year_num = int(row["year_num"])
                    month_name = self._month_name_pt(month_num)

                    count_value = int(row["count_value"])
                    avg_value = float(row["avg_value"])
                    min_value = float(row["min_value"])
                    max_value = float(row["max_value"])
                    sum_value = float(row["sum_value"])

                    chunks.append(
                        Chunk(
                            chunk_id=(
                                f"summary_monthly_entity_stats_{table}_{entity_col}_{metric_col}_"
                                f"{self._safe_id(entity_value)}_{month_key}"
                            ),
                            table="summary_time",
                            label=f"Resumo mensal por {entity_label}",
                            text=(
                                f"Em {month_name} de {year_num}, o {entity_label} {entity_value} "
                                f"registou em {table_label} para {metric_label}: "
                                f"média de {round(avg_value, 3)}, "
                                f"soma de {round(sum_value, 3)}, "
                                f"mínimo de {round(min_value, 3)}, "
                                f"máximo de {round(max_value, 3)}. "
                                f"O {entity_label} {entity_value} acumulou {round(sum_value, 3)} de {metric_label} "
                                f"em {month_name} de {year_num}. "
                                f"A média de {metric_label} do {entity_label} {entity_value} "
                                f"em {month_name} {year_num} foi {round(avg_value, 3)}."
                            ),
                            raw={
                                "chunk_kind": "summary",
                                "summary_type": "monthly_entity_numeric_stats",
                                "source_table": table,
                                "table_label": table_label,
                                "entity_column": entity_col,
                                "entity_label": entity_label,
                                "entity_value": entity_value,
                                "metric_column": metric_col,
                                "metric_label": metric_label,
                                "aggregation": "count_avg_sum_min_max",
                                "count_value": count_value,
                                "avg_value": avg_value,
                                "sum_value": sum_value,
                                "min_value": min_value,
                                "max_value": max_value,
                                "time_column": time_col,
                                "month": month_name,
                                "month_num": month_num,
                                "year": year_num,
                                "month_key": month_key,
                            },
                        )
                    )

        return chunks

    # ─────────────────────────────────────────────────────────────
    # Heurísticas automáticas
    # ─────────────────────────────────────────────────────────────

    def _detect_time_column(self, columns_metadata: List[Dict]) -> Optional[str]:
        candidates = []

        for c in columns_metadata:
            name = c["column_name"].lower()
            dtype = c["data_type"].lower()

            if (
                "timestamp" in dtype
                or dtype == "date"
                or name.endswith("_ts")
                or name.endswith("_date")
                or name.endswith("_at")
                or "time" in name
                or "date" in name
            ):
                candidates.append(name)

        priority = [
            "trip_start_ts",
            "trip_end_ts",
            "metric_ts",
            "bucket_ts",
            "alert_ts",
            "start_ts",
            "end_ts",
            "created_at",
            "updated_at",
            "date",
        ]

        for p in priority:
            if p in candidates:
                return p

        return candidates[0] if candidates else None

    def _detect_numeric_columns(self, columns_metadata: List[Dict]) -> List[str]:
        numeric_types = {
            "smallint",
            "integer",
            "bigint",
            "numeric",
            "real",
            "double precision",
            "decimal",
        }

        numeric_cols = []

        for c in columns_metadata:
            name = c["column_name"].lower()
            dtype = c["data_type"].lower()

            if dtype not in numeric_types:
                continue

            if name.endswith("_id") or name.endswith("_key"):
                continue

            numeric_cols.append(name)

        return numeric_cols[: self.max_numeric_columns]

    def _detect_entity_columns(self, conn, table: str, columns_metadata: List[Dict]) -> List[str]:
        entity_candidates = []

        text_types = {
            "text",
            "character varying",
            "character",
            "varchar",
        }

        for c in columns_metadata:
            name = c["column_name"].lower()
            dtype = c["data_type"].lower()

            if dtype not in text_types:
                continue

            if name.endswith("_id") or name.endswith("_key"):
                entity_candidates.append(name)

        scored_candidates = []

        for col in entity_candidates:
            stats = self._get_column_cardinality_stats(conn, table, col)
            if stats is None:
                continue

            total_rows = stats["total_rows"]
            distinct_values = stats["distinct_values"]
            sample_values = stats["sample_values"]

            if total_rows == 0 or distinct_values <= 1:
                continue

            distinct_ratio = distinct_values / total_rows

            if distinct_ratio > 0.9:
                continue

            if self._mostly_uuid_like(sample_values):
                continue

            scored_candidates.append((col, distinct_ratio, distinct_values))

        scored_candidates.sort(key=lambda x: (x[1], -x[2]))

        return [col for col, _, _ in scored_candidates[: self.max_entity_columns]]

    def _get_column_cardinality_stats(self, conn, table: str, column: str) -> Optional[Dict]:
        query = f'''
            SELECT
                COUNT(*) AS total_rows,
                COUNT(DISTINCT "{column}") AS distinct_values,
                ARRAY(
                    SELECT DISTINCT "{column}"
                    FROM "{self.schema}"."{table}"
                    WHERE "{column}" IS NOT NULL
                    LIMIT 10
                ) AS sample_values
            FROM "{self.schema}"."{table}"
            WHERE "{column}" IS NOT NULL
        '''

        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(query)
                row = cur.fetchone()

                if not row:
                    return None

                return {
                    "total_rows": int(row["total_rows"]),
                    "distinct_values": int(row["distinct_values"]),
                    "sample_values": list(row["sample_values"] or []),
                }

        except Exception as exc:
            logger.warning(
                "Erro ao calcular cardinalidade de %s.%s: %s",
                table,
                column,
                exc,
            )
            return None

    def _mostly_uuid_like(self, values: List) -> bool:
        if not values:
            return False

        matches = 0
        checked = 0

        for v in values:
            if v is None:
                continue

            checked += 1

            if _UUID_RE.match(str(v)):
                matches += 1

        if checked == 0:
            return False

        return (matches / checked) >= 0.7


    def _entity_display_name(self, column_name: str) -> str:
        name = column_name.lower()

        if "bus" in name:
            return "autocarro"
        if "vehicle" in name:
            return "veículo"
        if "route" in name:
            return "rota"
        if "category" in name:
            return "categoria"
        if "status" in name:
            return "estado"

        return self._humanize_name(column_name)

    # ─────────────────────────────────────────────────────────────
    # Helpers SQL
    # ─────────────────────────────────────────────────────────────

    def _scalar(self, conn, query: str):
        try:
            with conn.cursor() as cur:
                cur.execute(query)
                row = cur.fetchone()
                return row[0] if row else None
        except Exception as exc:
            logger.warning("Erro em query escalar: %s", exc)
            return None

    def _row(self, conn, query: str):
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(query)
                return cur.fetchone()
        except Exception as exc:
            logger.warning("Erro em query única: %s", exc)
            return None

    def _rows(self, conn, query: str):
        try:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(query)
                return cur.fetchall()
        except Exception as exc:
            logger.warning("Erro em query de resumo: %s", exc)
            return []

    # ─────────────────────────────────────────────────────────────
    # Utilitários
    # ─────────────────────────────────────────────────────────────

    @staticmethod
    def _humanize_name(name: str) -> str:
        return name.replace("_", " ")

    def _humanize_column_name(self, column_name: str) -> str:
        mapping = {
            "battery_start_kw": "carga da bateria no início da viagem",
            "battery_end_kw": "carga da bateria no fim da viagem",
            "battery_consumed_kw": "consumo de bateria",
            "distance_km": "distância percorrida em quilómetros",
            "travel_time_min": "tempo de viagem em minutos",
            "trip_id": "identificador da viagem",
            "fact_trip_id": "identificador interno da viagem",
            "bus_id": "autocarro",
            "vehicle_id": "veículo",
            "route_id": "rota",
            "origin": "origem",
            "destination": "destino",
            "trip_start_ts": "instante de início da viagem",
            "trip_end_ts": "instante de fim da viagem",
            "avg_speed": "velocidade média",
            "avg_battery_pct": "percentagem média de bateria",
            "max_mileage": "quilometragem máxima",
            "alert_ts": "instante do alerta",
            "category": "categoria",
            "status": "estado",
            "description": "descrição",
            "metric_name": "nome da métrica",
            "metric_value": "valor da métrica",
            "metric_ts": "instante da métrica",
            "bucket_ts": "instante agregado",
            "start_ts": "instante de início",
            "end_ts": "instante de fim",
            "updated_at": "instante de atualização",
            "created_at": "instante de criação",
        }

        return mapping.get(column_name, column_name.replace("_", " "))

    @staticmethod
    def _month_name_pt(month_num: int) -> str:
        months = {
            1: "janeiro",
            2: "fevereiro",
            3: "março",
            4: "abril",
            5: "maio",
            6: "junho",
            7: "julho",
            8: "agosto",
            9: "setembro",
            10: "outubro",
            11: "novembro",
            12: "dezembro",
        }

        return months.get(month_num, f"mês_{month_num}")

    @staticmethod
    def _safe_id(value) -> str:
        text = str(value)
        text = text.replace(" ", "_").replace("/", "_").replace(":", "_").replace("-", "_")
        return text[:80]

    def _serialize_row(self, label: str, row: dict) -> str:
        parts = [label]

        for key, value in row.items():
            if value is None:
                continue

            if isinstance(value, dict):
                value = json.dumps(value, ensure_ascii=False)
            elif hasattr(value, "isoformat"):
                value = value.isoformat()
            elif hasattr(value, "total_seconds"):
                total = int(value.total_seconds())
                h, m = divmod(total // 60, 60)
                value = f"{h}h{m:02d}m"

            readable_key = self._humanize_column_name(key)
            parts.append(f"{readable_key}: {value}")

        return " | ".join(parts)