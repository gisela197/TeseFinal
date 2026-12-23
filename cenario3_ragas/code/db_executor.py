"""
db_executor.py — utilitário simples de execução/diagnóstico.

O Cenário 3 usa DBLoader para construir chunks agregados, mas este executor
fica disponível para testes rápidos de ligação à base de dados.
"""

import psycopg2
from psycopg2.extras import RealDictCursor


class DBExecutor:
    def __init__(self, db_config):
        params = dict(db_config)
        if "database" in params and "dbname" not in params:
            params["dbname"] = params.pop("database")
        params.pop("schema", None)
        self.connection = psycopg2.connect(**params, cursor_factory=RealDictCursor)
        self.cursor = self.connection.cursor()

    def test_connection(self):
        self.cursor.execute("SELECT 1 AS ok;")
        return self.cursor.fetchone()

    def close_connection(self):
        self.cursor.close()
        self.connection.close()
