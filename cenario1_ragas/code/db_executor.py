import os
import re
from typing import Dict, List, Optional

import psycopg2
from psycopg2.extras import RealDictCursor


class DBExecutor:
    def __init__(self):
        self.conn_params = {
            "host": "localhost",
            "port": 5432,
            "dbname": "baas",
            "user": "postgres",
            "password": "postgres",
        }
    
        self.schema = "analytics"
        self._metadata = None

        print(" A TESTAR CONEXÃO...")
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1 AS ok;")
                _ = cur.fetchone()
        print("CONEXÃO OK!")

    def _connect(self):
        return psycopg2.connect(
            **self.conn_params,
            cursor_factory=RealDictCursor
        )

    def execute_rag_query(self, sql: str) -> Dict:
        try:
            with self._connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql)
                    rows = cur.fetchall() if cur.description else []

            return {
                "success": True,
                "row_count": len(rows),
                "data": rows,
                "error": None
            }
        except Exception as e:
            return {
                "success": False,
                "row_count": 0,
                "data": [],
                "error": str(e)
            }

    def _load_metadata(self):
        if self._metadata is not None:
            return self._metadata

        with self._connect() as conn:
            tables = self._load_tables(conn)
            columns = self._load_columns(conn)
            primary_keys = self._load_primary_keys(conn)
            foreign_keys = self._load_foreign_keys(conn)

        self._metadata = {
            "schema": self.schema,
            "tables": tables,
            "columns": columns,
            "primary_keys": primary_keys,
            "foreign_keys": foreign_keys,
        }
        return self._metadata

    def _load_tables(self, conn) -> List[str]:
        sql = """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = %s
          AND table_type IN ('BASE TABLE', 'VIEW')
        ORDER BY table_name;
        """
        with conn.cursor() as cur:
            cur.execute(sql, (self.schema,))
            rows = cur.fetchall()
        return [r["table_name"] for r in rows]

    def _load_columns(self, conn) -> Dict[str, List[str]]:
        sql = """
        SELECT table_name, column_name, ordinal_position
        FROM information_schema.columns
        WHERE table_schema = %s
        ORDER BY table_name, ordinal_position;
        """
        with conn.cursor() as cur:
            cur.execute(sql, (self.schema,))
            rows = cur.fetchall()

        result: Dict[str, List[str]] = {}
        for row in rows:
            result.setdefault(row["table_name"], []).append(row["column_name"])
        return result

    def _load_primary_keys(self, conn) -> Dict[str, List[str]]:
        sql = """
        SELECT
            tc.table_name,
            kcu.column_name,
            kcu.ordinal_position
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        WHERE tc.constraint_type = 'PRIMARY KEY'
          AND tc.table_schema = %s
        ORDER BY tc.table_name, kcu.ordinal_position;
        """
        with conn.cursor() as cur:
            cur.execute(sql, (self.schema,))
            rows = cur.fetchall()

        result: Dict[str, List[str]] = {}
        for row in rows:
            result.setdefault(row["table_name"], []).append(row["column_name"])
        return result

    def _load_foreign_keys(self, conn) -> List[Dict]:
        sql = """
        SELECT
            tc.table_name AS source_table,
            kcu.column_name AS source_column,
            ccu.table_name AS target_table,
            ccu.column_name AS target_column,
            tc.constraint_name
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu
          ON tc.constraint_name = kcu.constraint_name
         AND tc.table_schema = kcu.table_schema
        JOIN information_schema.constraint_column_usage ccu
          ON ccu.constraint_name = tc.constraint_name
         AND ccu.table_schema = tc.table_schema
        WHERE tc.constraint_type = 'FOREIGN KEY'
          AND tc.table_schema = %s
        ORDER BY source_table, source_column;
        """
        with conn.cursor() as cur:
            cur.execute(sql, (self.schema,))
            rows = cur.fetchall()

        return list(rows)

    def qualify_table(self, table_name: str) -> str:
        return f"{self.schema}.{table_name}"

    def qualify_field(self, table_name: str, column_name: str) -> str:
        return f"{self.schema}.{table_name}.{column_name}"

    def get_columns(self, table_name: str) -> List[str]:
        metadata = self._load_metadata()
        return metadata["columns"].get(table_name, [])

    def has_column(self, table_name: str, column_name: str) -> bool:
        return column_name in self.get_columns(table_name)

    def get_join_sql(self, source_table: str, target_table: str) -> Optional[str]:
        metadata = self._load_metadata()

        for fk in metadata["foreign_keys"]:
            if fk["source_table"] == source_table and fk["target_table"] == target_table:
                return (
                    f"JOIN {self.qualify_table(target_table)} "
                    f"ON {self.qualify_field(source_table, fk['source_column'])} = "
                    f"{self.qualify_field(target_table, fk['target_column'])}"
                )

        for fk in metadata["foreign_keys"]:
            if fk["source_table"] == target_table and fk["target_table"] == source_table:
                return (
                    f"JOIN {self.qualify_table(target_table)} "
                    f"ON {self.qualify_field(target_table, fk['source_column'])} = "
                    f"{self.qualify_field(source_table, fk['target_column'])}"
                )

        return None

    def qualify_expression(self, expression: str) -> str:
        """
        Converte referências do tipo tabela.coluna para schema.tabela.coluna.
        Ex.: fact_metric_value.bookings -> analytics.fact_metric_value.bookings
        """
        metadata = self._load_metadata()
        sql = expression

        for table_name in metadata["tables"]:
            pattern = rf"(?<![\w\.]){re.escape(table_name)}\."
            replacement = f"{self.schema}.{table_name}."
            sql = re.sub(pattern, replacement, sql)

        return sql

    def detect_best_time_column(self, question: str, table_name: str) -> str:
        q = question.lower()
        cols = self.get_columns(table_name)

        if "semana" in q:
            for candidate in ["iso_week", "week", "week_of_year"]:
                if candidate in cols:
                    return candidate

        if "mes" in q:
            for candidate in ["month", "month_num", "month_name"]:
                if candidate in cols:
                    return candidate

        for candidate in ["day", "date", "bucket_start_ts", "bucket_start", "timestamp", "time_id"]:
            if candidate in cols:
                return candidate

        return cols[0] if cols else "id"

    def format_schema_for_prompt(self, table_names: List[str]) -> str:
        metadata = self._load_metadata()
        lines = []

        for table_name in table_names:
            cols = metadata["columns"].get(table_name, [])
            if not cols:
                continue

            lines.append(f"TABLE {self.qualify_table(table_name)}")
            for col in cols:
                lines.append(f"  - {col}")
            lines.append("")

        return "\n".join(lines).strip()
    
    def get_full_schema(self):
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT t.table_name, c.column_name
                    FROM information_schema.tables t
                    JOIN information_schema.columns c ON t.table_name = c.table_name
                    WHERE t.table_schema = %s AND t.table_type = 'BASE TABLE'
                    ORDER BY t.table_name, c.ordinal_position
                """, (self.schema,))
                rows = cur.fetchall()
        
        lines = []
        current_table = None
        for row in rows:
            table = row['table_name']
            col = row['column_name']
            if table != current_table:
                current_table = table
                lines.append(f"TABLE analytics.{table}")
            lines.append(f"  - {col}")
        
        return "\n".join(lines)