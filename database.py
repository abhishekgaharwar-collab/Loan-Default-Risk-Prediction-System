"""SQLite storage for users and past predictions."""
import json
import sqlite3
from contextlib import closing

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id),
    created_at TEXT DEFAULT (datetime('now', 'localtime')),
    applicant_name TEXT NOT NULL,
    inputs TEXT NOT NULL,
    probability REAL NOT NULL,
    level TEXT NOT NULL,
    decision TEXT NOT NULL
);
"""


def connect(path):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def init(path):
    with closing(connect(path)) as conn, conn:
        conn.executescript(SCHEMA)


def query(path, sql, args=()):
    with closing(connect(path)) as conn, conn:
        return conn.execute(sql, args).fetchall()


def save_prediction(path, user_id, name, inputs, result):
    query(path, "INSERT INTO predictions (user_id, applicant_name, inputs, probability,"
                " level, decision) VALUES (?, ?, ?, ?, ?, ?)",
          (user_id, name, json.dumps(inputs), result["probability"],
           result["level"], result["decision"]))
