"""SQLite: collections, files, skills. One short-lived connection per operation."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS collections (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE COLLATE NOCASE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS files (
    id            INTEGER PRIMARY KEY,
    collection_id INTEGER NOT NULL REFERENCES collections(id),
    name          TEXT NOT NULL,
    tags          TEXT NOT NULL DEFAULT '[]',   -- JSON list of lowercase strings
    description   TEXT NOT NULL DEFAULT '',
    source_date   TEXT NOT NULL DEFAULT '',     -- free YYYY-MM-DD, optional
    filename      TEXT NOT NULL,                -- original upload name, display only
    kind          TEXT NOT NULL CHECK (kind IN ('md', 'pdf')),
    size          INTEGER NOT NULL,
    sha256        TEXT NOT NULL UNIQUE,
    chunk_count   INTEGER NOT NULL DEFAULT 0,
    status        TEXT NOT NULL DEFAULT 'pending',  -- pending|indexing|ready|no_text|error
    error         TEXT NOT NULL DEFAULT '',
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS files_collection ON files(collection_id);

CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chats (
    id         INTEGER PRIMARY KEY,
    title      TEXT NOT NULL DEFAULT 'New chat',
    model      TEXT NOT NULL,
    settings   TEXT NOT NULL,                   -- JSON: rag, collections, tags, params, think
    skills     TEXT NOT NULL DEFAULT '[]',      -- JSON list of active skill slugs, in order
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY,
    chat_id    INTEGER NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role       TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'note')),
    content    TEXT NOT NULL,
    thinking   TEXT NOT NULL DEFAULT '',
    sources    TEXT NOT NULL DEFAULT '[]',      -- JSON list of cited chunks
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat_id, id);

CREATE TABLE IF NOT EXISTS skills (
    id         INTEGER PRIMARY KEY,
    slug       TEXT NOT NULL UNIQUE,
    content    TEXT NOT NULL,                   -- full markdown incl. frontmatter
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:  # commit on success, rollback on error
                yield conn
        finally:
            conn.close()

    def one(self, sql: str, *args):
        with self.connect() as conn:
            return conn.execute(sql, args).fetchone()

    def all(self, sql: str, *args):
        with self.connect() as conn:
            return conn.execute(sql, args).fetchall()

    def get_meta(self, key: str) -> str | None:
        row = self.one("SELECT value FROM meta WHERE key=?", key)
        return row["value"] if row else None

    def set_meta(self, key: str, value: str) -> None:
        self.run("INSERT INTO meta(key, value) VALUES (?, ?) "
                 "ON CONFLICT(key) DO UPDATE SET value=excluded.value", key, value)

    def run(self, sql: str, *args) -> int:
        """Execute a write; returns lastrowid."""
        with self.connect() as conn:
            return conn.execute(sql, args).lastrowid
