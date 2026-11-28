"""Database connection helpers (local PostgreSQL or hosted, e.g. Neon).

Configuration comes only from environment variables (Streamlit Cloud exposes
its secrets as environment variables too). Nothing sensitive lives in code.

  DB_HOST      default "/tmp"   (unix socket; use the Neon host when deployed)
  DB_PORT      default "5432"
  DB_NAME      default "bank_db"
  DB_USER      default: your OS user name
  DB_PASSWORD  default: none
  DB_SSLMODE   default: not set (use "require" for Neon)
"""
import getpass
import os

import pandas as pd
import psycopg2


def get_connection():
    params = {
        "host": os.environ.get("DB_HOST", "/tmp"),
        "port": os.environ.get("DB_PORT", "5432"),
        "dbname": os.environ.get("DB_NAME", "bank_db"),
        "user": os.environ.get("DB_USER", getpass.getuser()),
    }
    if os.environ.get("DB_PASSWORD"):
        params["password"] = os.environ["DB_PASSWORD"]
    if os.environ.get("DB_SSLMODE"):
        params["sslmode"] = os.environ["DB_SSLMODE"]
    return psycopg2.connect(**params)


def run_query(sql, params=None):
    """Run a SELECT and return a pandas DataFrame."""
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            cols = [d[0] for d in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)
    finally:
        conn.close()


def run_readonly_query(sql, timeout_ms=10000, max_rows=500):
    """Run a query in a read-only transaction with a timeout and row limit.
    Used by the AI assistant."""
    conn = get_connection()
    try:
        conn.set_session(readonly=True, autocommit=False)
        with conn.cursor() as cur:
            cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
            cur.execute(sql)
            cols = [d[0] for d in cur.description]
            rows = cur.fetchmany(max_rows)
        conn.rollback()
        return pd.DataFrame(rows, columns=cols)
    finally:
        conn.close()


if __name__ == "__main__":
    conn = get_connection()
    with conn.cursor() as cur:
        cur.execute("SELECT version()")
        print("Connected:", cur.fetchone()[0])
    conn.close()
