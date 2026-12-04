"""SQLite storage: users, request logs and the answer cache."""
import json
import sqlite3
import time

from . import config, auth

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('volunteer', 'team_lead'))
);
CREATE TABLE IF NOT EXISTS logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    username TEXT NOT NULL,
    role TEXT NOT NULL,
    source TEXT,
    question TEXT,
    answer TEXT,
    citations TEXT,
    flags TEXT,
    status TEXT,
    refusal_reason TEXT,
    tokens_in INTEGER DEFAULT 0,
    tokens_out INTEGER DEFAULT 0,
    latency_ms INTEGER DEFAULT 0,
    cached INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS cache (
    key TEXT PRIMARY KEY,
    role TEXT NOT NULL,
    value TEXT NOT NULL,
    created REAL NOT NULL
);
"""


def connect():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(config.DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = connect()
    conn.executescript(SCHEMA)
    conn.commit()
    conn.close()


def seed_users():
    """Creates one Volunteer and one Team Lead (demo credentials come from .env). Safe to call repeatedly."""
    conn = connect()
    for username, password, role in [
        ("volunteer", config.DEMO_VOLUNTEER_PASSWORD, config.ROLE_VOLUNTEER),
        ("teamlead", config.DEMO_TEAMLEAD_PASSWORD, config.ROLE_TEAM_LEAD),
    ]:
        exists = conn.execute("SELECT 1 FROM users WHERE username = ?", (username,)).fetchone()
        if not exists:
            conn.execute("INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
                         (username, auth.hash_password(password), role))
    conn.commit()
    conn.close()


def get_user(username):
    conn = connect()
    row = conn.execute("SELECT username, password_hash, role FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    return dict(row) if row else None


# ---------------------------------------------------------------- logs
def insert_log(entry):
    conn = connect()
    cur = conn.execute(
        "INSERT INTO logs (ts, username, role, source, question, answer, citations, flags, status, refusal_reason,"
        " tokens_in, tokens_out, latency_ms, cached) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (entry["ts"], entry["username"], entry["role"], entry.get("source"), entry.get("question"),
         entry.get("answer"), json.dumps(entry.get("citations", [])), json.dumps(entry.get("flags", [])),
         entry.get("status"), entry.get("refusal_reason"), int(entry.get("tokens_in", 0)),
         int(entry.get("tokens_out", 0)), int(entry.get("latency_ms", 0)), 1 if entry.get("cached") else 0))
    conn.commit()
    log_id = cur.lastrowid
    conn.close()
    return log_id


def fetch_logs(limit=100):
    conn = connect()
    rows = conn.execute("SELECT * FROM logs ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    conn.close()
    out = []
    for r in rows:
        d = dict(r)
        d["citations"] = json.loads(d["citations"] or "[]")
        d["flags"] = json.loads(d["flags"] or "[]")
        out.append(d)
    return out


# ---------------------------------------------------------------- cache
def cache_get(key):
    conn = connect()
    row = conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
    conn.close()
    return json.loads(row["value"]) if row else None


def cache_put(key, role, value):
    conn = connect()
    conn.execute("INSERT OR REPLACE INTO cache (key, role, value, created) VALUES (?,?,?,?)",
                 (key, role, json.dumps(value), time.time()))
    conn.commit()
    conn.close()
