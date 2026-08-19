

import os
import sqlite3

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "support.db")


def _get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # lets us access columns by name
    return conn


def init_db():
    """Create tables if they don't exist, and seed with sample data."""
    conn = _get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            customer_id TEXT PRIMARY KEY,
            order_id TEXT NOT NULL,
            status TEXT NOT NULL,
            total REAL NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS accounts (
            customer_id TEXT PRIMARY KEY,
            plan TEXT NOT NULL,
            payment_method TEXT NOT NULL,
            past_due INTEGER NOT NULL
        )
    """)

    # Seed only if empty, so re-running init_db() doesn't duplicate rows
    cursor.execute("SELECT COUNT(*) FROM orders")
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            "INSERT INTO orders (customer_id, order_id, status, total) VALUES (?, ?, ?, ?)",
            [
                ("demo-customer-1", "ORD-1042", "delivered", 49.99),
                ("demo-customer-2", "ORD-2071", "in_transit", 129.50),
                ("demo-customer-3", "ORD-3004", "delivered", 19.99),
            ],
        )

    cursor.execute("SELECT COUNT(*) FROM accounts")
    if cursor.fetchone()[0] == 0:
        cursor.executemany(
            "INSERT INTO accounts (customer_id, plan, payment_method, past_due) VALUES (?, ?, ?, ?)",
            [
                ("demo-customer-1", "pro", "visa ending 4242", 0),
                ("demo-customer-2", "free", "mastercard ending 8890", 1),
                ("demo-customer-3", "pro", "visa ending 1123", 0),
            ],
        )

    conn.commit()
    conn.close()


def get_order(customer_id: str) -> dict | None:
    """Real SQL query -- returns the order row for this customer, or None."""
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM orders WHERE customer_id = ?", (customer_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None


def get_account(customer_id: str) -> dict | None:
    """Real SQL query -- returns the account row for this customer, or None."""
    conn = _get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM accounts WHERE customer_id = ?", (customer_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        result = dict(row)
        result["past_due"] = bool(result["past_due"])  # SQLite has no bool type
        return result
    return None


# Ensure the database exists and is seeded the moment this module loads,
# so tools.py can just call get_order/get_account without worrying about setup.
init_db()