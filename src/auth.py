import sqlite3
import secrets
from functools import wraps
from flask import request, jsonify
from pathlib import Path
from config import config

DB_PATH = config.BASE_DIR / "api_keys.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS api_keys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            key TEXT UNIQUE NOT NULL,
            platform_name TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    conn.commit()
    conn.close()

def generate_api_key(platform_name: str) -> str:
    init_db()
    key = secrets.token_urlsafe(32)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("INSERT INTO api_keys (key, platform_name) VALUES (?, ?)", (key, platform_name))
    conn.commit()
    conn.close()
    return key

def get_internal_key() -> str:
    """Gets or creates the internal web UI key."""
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT key FROM api_keys WHERE platform_name = 'Internal Web UI'")
    row = cursor.fetchone()
    if row:
        conn.close()
        return row[0]
    
    key = secrets.token_urlsafe(32)
    cursor.execute("INSERT INTO api_keys (key, platform_name) VALUES (?, ?)", (key, 'Internal Web UI'))
    conn.commit()
    conn.close()
    return key

def is_valid_key(key: str) -> bool:
    if not key:
        return False
    init_db()
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT 1 FROM api_keys WHERE key = ?", (key,))
    row = cursor.fetchone()
    conn.close()
    return bool(row)

def require_api_key(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        key = request.headers.get("X-API-Key")
        if not key or not is_valid_key(key):
            return jsonify({"error": "Unauthorized. Please provide a valid X-API-Key header."}), 401
        return f(*args, **kwargs)
    return decorated_function
