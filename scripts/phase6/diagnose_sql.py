from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path.cwd()
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import psycopg

from lendscope.phase6.sql_export import (
    load_database_environment,
    load_ddl,
)

print("[1/4] Loading database connection settings...")

settings = load_database_environment(ROOT)

print(
    "Host:", settings["host"],
    "Port:", settings["port"],
    "Database:", settings["dbname"],
    "User:", settings["user"],
)

print("\n[2/4] Connecting to PostgreSQL...")

try:
    connection = psycopg.connect(**settings)
except Exception as exc:
    print("\nDATABASE CONNECTION FAILED")
    print("Exception:", repr(exc))
    if isinstance(exc, psycopg.Error):
        print("SQLSTATE:", exc.sqlstate)
        print("Primary:", exc.diag.message_primary)
        print("Detail:", exc.diag.message_detail)
        print("Hint:", exc.diag.message_hint)
    raise SystemExit(2)

try:
    with connection.cursor() as cursor:

        cursor.execute("""
            SELECT
                current_database(),
                current_user,
                current_setting('server_version'),
                has_database_privilege(
                    current_user,
                    current_database(),
                    'CREATE'
                )
        """)

        database, user, version, can_create_schema = cursor.fetchone()

        print("Database:", database)
        print("User:", user)
        print("PostgreSQL:", version)
        print("Database CREATE privilege:", can_create_schema)

        cursor.execute("""
            SELECT
                schema_name,
                schema_owner
            FROM information_schema.schemata
            WHERE schema_name = 'model_risk'
        """)

        existing_schema = cursor.fetchone()

        if existing_schema:
            print("Existing model_risk schema:", existing_schema)

            cursor.execute("""
                SELECT
                    has_schema_privilege(
                        current_user,
                        'model_risk',
                        'USAGE'
                    ),
                    has_schema_privilege(
                        current_user,
                        'model_risk',
                        'CREATE'
                    )
            """)

            print(
                "Schema USAGE/CREATE privileges:",
                cursor.fetchone(),
            )
        else:
            print("model_risk schema does not exist yet.")

    connection.commit()

    print("\n[3/4] Testing the Phase 6 DDL...")

    try:
        load_ddl(ROOT, connection)
        connection.commit()

        print("DDL EXECUTION PASSED.")
        print("The model_risk schema and tables are ready.")

    except Exception as exc:
        connection.rollback()

        print("\nDDL EXECUTION FAILED")
        print("=" * 60)
        print("Exception type:", type(exc).__name__)
        print("Exception:", repr(exc))

        if isinstance(exc, psycopg.Error):
            print("SQLSTATE:", exc.sqlstate)
            print("Primary:", exc.diag.message_primary)
            print("Detail:", exc.diag.message_detail)
            print("Hint:", exc.diag.message_hint)
            print("Context:", exc.diag.context)
            print("Position:", exc.diag.statement_position)

        print("=" * 60)

        raise SystemExit(3)

    print("\n[4/4] Checking created Phase 6 tables...")

    with connection.cursor() as cursor:
        cursor.execute("""
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'model_risk'
            ORDER BY table_name
        """)

        tables = cursor.fetchall()

        for table in tables:
            print("Created:", table[0])

    connection.commit()

    print("\nPHASE 6 DATABASE DIAGNOSTIC COMPLETED")

finally:
    connection.close()
