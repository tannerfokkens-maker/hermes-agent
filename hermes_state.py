#!/usr/bin/env python3
"""
SQLite State Store for Hermes Agent.

Provides persistent session storage with FTS5 full-text search, replacing
the per-session JSONL file approach. Stores session metadata, full message
history, and model configuration for CLI and gateway sessions.

Key design decisions:
- WAL mode for concurrent readers + one writer (gateway multi-platform)
- FTS5 virtual table for fast text search across all session messages
- Compression-triggered session splitting via parent_session_id chains
- Batch runner and RL trajectories are NOT stored here (separate systems)
- Session source tagging ('cli', 'telegram', 'discord', etc.) for filtering
"""

import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from hermes_constants import get_hermes_home
from typing import Dict, Any, List, Optional


DEFAULT_DB_PATH = get_hermes_home() / "state.db"

SCHEMA_VERSION = 8
SEMANTIC_SCOPE_COOL_TURNS = 6
SEMANTIC_HOT_CHAR_BUDGET = 1400
SEMANTIC_GAUGE_WARN_PCT = 70
SEMANTIC_GAUGE_ARCHIVE_PCT = 85
SEMANTIC_GAUGE_TARGET_PCT = 70

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    user_id TEXT,
    model TEXT,
    model_config TEXT,
    system_prompt TEXT,
    parent_session_id TEXT,
    started_at REAL NOT NULL,
    ended_at REAL,
    end_reason TEXT,
    message_count INTEGER DEFAULT 0,
    tool_call_count INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cache_read_tokens INTEGER DEFAULT 0,
    cache_write_tokens INTEGER DEFAULT 0,
    reasoning_tokens INTEGER DEFAULT 0,
    billing_provider TEXT,
    billing_base_url TEXT,
    billing_mode TEXT,
    estimated_cost_usd REAL,
    actual_cost_usd REAL,
    cost_status TEXT,
    cost_source TEXT,
    pricing_version TEXT,
    title TEXT,
    FOREIGN KEY (parent_session_id) REFERENCES sessions(id)
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT,
    tool_call_id TEXT,
    tool_calls TEXT,
    tool_name TEXT,
    timestamp REAL NOT NULL,
    token_count INTEGER,
    finish_reason TEXT,
    reasoning TEXT,
    reasoning_details TEXT,
    codex_reasoning_items TEXT
);

CREATE INDEX IF NOT EXISTS idx_sessions_source ON sessions(source);
CREATE INDEX IF NOT EXISTS idx_sessions_parent ON sessions(parent_session_id);
CREATE INDEX IF NOT EXISTS idx_sessions_started ON sessions(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, timestamp);
"""

EPISODES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL UNIQUE,
    session_id TEXT REFERENCES sessions(id),
    source TEXT NOT NULL,
    user_id TEXT,
    kind TEXT DEFAULT 'event',
    source_kind TEXT DEFAULT 'turn_capture',
    summary TEXT NOT NULL,
    excerpt TEXT,
    witness_snippets TEXT,
    tags TEXT,
    source_message_ids TEXT,
    search_text TEXT NOT NULL,
    salience INTEGER DEFAULT 0,
    ref_count INTEGER DEFAULT 1,
    last_reinforced_at REAL,
    last_recalled_at REAL,
    consolidated_at REAL,
    started_at REAL NOT NULL,
    ended_at REAL NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
"""

EPISODES_INDEX_SQL = """
CREATE INDEX IF NOT EXISTS idx_episodes_source ON episodes(source);
CREATE INDEX IF NOT EXISTS idx_episodes_user ON episodes(user_id);
CREATE INDEX IF NOT EXISTS idx_episodes_started ON episodes(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_episodes_session ON episodes(session_id, started_at DESC);
CREATE INDEX IF NOT EXISTS idx_episodes_kind_started ON episodes(kind, started_at DESC);
"""

SEMANTIC_MEMORY_SQL = """
CREATE TABLE IF NOT EXISTS semantic_scopes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    label TEXT NOT NULL,
    source TEXT NOT NULL,
    user_id TEXT,
    status TEXT NOT NULL DEFAULT 'active',
    last_active_turn INTEGER DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    UNIQUE(label, source, user_id)
);

CREATE TABLE IF NOT EXISTS semantic_facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL UNIQUE,
    scope_id INTEGER REFERENCES semantic_scopes(id),
    source TEXT NOT NULL,
    user_id TEXT,
    fact_type TEXT NOT NULL,
    target TEXT NOT NULL,
    content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'hot',
    salience INTEGER DEFAULT 0,
    ref_count INTEGER DEFAULT 1,
    last_reinforced_at REAL,
    last_recalled_at REAL,
    source_episode_ids TEXT,
    source_message_ids TEXT,
    search_text TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_semantic_scopes_source_user ON semantic_scopes(source, user_id, status);
CREATE INDEX IF NOT EXISTS idx_semantic_facts_source_user ON semantic_facts(source, user_id, status);
CREATE INDEX IF NOT EXISTS idx_semantic_facts_scope ON semantic_facts(scope_id, status);
CREATE INDEX IF NOT EXISTS idx_semantic_facts_salience ON semantic_facts(status, salience DESC, updated_at DESC);
"""

FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content,
    content=messages,
    content_rowid=id
);

CREATE TRIGGER IF NOT EXISTS messages_fts_insert AFTER INSERT ON messages BEGIN
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_delete AFTER DELETE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES('delete', old.id, old.content);
END;

CREATE TRIGGER IF NOT EXISTS messages_fts_update AFTER UPDATE ON messages BEGIN
    INSERT INTO messages_fts(messages_fts, rowid, content) VALUES('delete', old.id, old.content);
    INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
"""

EPISODES_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
    search_text,
    content=episodes,
    content_rowid=id
);

CREATE TRIGGER IF NOT EXISTS episodes_fts_insert AFTER INSERT ON episodes BEGIN
    INSERT INTO episodes_fts(rowid, search_text) VALUES (new.id, new.search_text);
END;

CREATE TRIGGER IF NOT EXISTS episodes_fts_delete AFTER DELETE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, search_text) VALUES('delete', old.id, old.search_text);
END;

CREATE TRIGGER IF NOT EXISTS episodes_fts_update AFTER UPDATE ON episodes BEGIN
    INSERT INTO episodes_fts(episodes_fts, rowid, search_text) VALUES('delete', old.id, old.search_text);
    INSERT INTO episodes_fts(rowid, search_text) VALUES (new.id, new.search_text);
END;
"""

SEMANTIC_FACTS_FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS semantic_facts_fts USING fts5(
    search_text,
    content=semantic_facts,
    content_rowid=id
);

CREATE TRIGGER IF NOT EXISTS semantic_facts_fts_insert AFTER INSERT ON semantic_facts BEGIN
    INSERT INTO semantic_facts_fts(rowid, search_text) VALUES (new.id, new.search_text);
END;

CREATE TRIGGER IF NOT EXISTS semantic_facts_fts_delete AFTER DELETE ON semantic_facts BEGIN
    INSERT INTO semantic_facts_fts(semantic_facts_fts, rowid, search_text) VALUES('delete', old.id, old.search_text);
END;

CREATE TRIGGER IF NOT EXISTS semantic_facts_fts_update AFTER UPDATE ON semantic_facts BEGIN
    INSERT INTO semantic_facts_fts(semantic_facts_fts, rowid, search_text) VALUES('delete', old.id, old.search_text);
    INSERT INTO semantic_facts_fts(rowid, search_text) VALUES (new.id, new.search_text);
END;
"""


class SessionDB:
    """
    SQLite-backed session storage with FTS5 search.

    Thread-safe for the common gateway pattern (multiple reader threads,
    single writer via WAL mode). Each method opens its own cursor.
    """

    def __init__(self, db_path: Path = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            # 30s gives the WAL writer (CLI or gateway) time to finish a batch
            # flush before the concurrent reader/writer gives up.  10s was too
            # short when the CLI is doing frequent memory flushes.
            timeout=30.0,
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

        self._init_schema()

    def _init_schema(self):
        """Create tables and FTS if they don't exist, run migrations."""
        cursor = self._conn.cursor()

        cursor.executescript(SCHEMA_SQL)
        cursor.executescript(EPISODES_TABLE_SQL)
        cursor.executescript(SEMANTIC_MEMORY_SQL)

        # Check schema version and run migrations
        cursor.execute("SELECT version FROM schema_version LIMIT 1")
        row = cursor.fetchone()
        if row is None:
            cursor.execute("INSERT INTO schema_version (version) VALUES (?)", (SCHEMA_VERSION,))
        else:
            current_version = row["version"] if isinstance(row, sqlite3.Row) else row[0]
            if current_version < 2:
                # v2: add finish_reason column to messages
                try:
                    cursor.execute("ALTER TABLE messages ADD COLUMN finish_reason TEXT")
                except sqlite3.OperationalError:
                    pass  # Column already exists
                cursor.execute("UPDATE schema_version SET version = 2")
            if current_version < 3:
                # v3: add title column to sessions
                try:
                    cursor.execute("ALTER TABLE sessions ADD COLUMN title TEXT")
                except sqlite3.OperationalError:
                    pass  # Column already exists
                cursor.execute("UPDATE schema_version SET version = 3")
            if current_version < 4:
                # v4: add unique index on title (NULLs allowed, only non-NULL must be unique)
                try:
                    cursor.execute(
                        "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_title_unique "
                        "ON sessions(title) WHERE title IS NOT NULL"
                    )
                except sqlite3.OperationalError:
                    pass  # Index already exists
                cursor.execute("UPDATE schema_version SET version = 4")
            if current_version < 5:
                new_columns = [
                    ("cache_read_tokens", "INTEGER DEFAULT 0"),
                    ("cache_write_tokens", "INTEGER DEFAULT 0"),
                    ("reasoning_tokens", "INTEGER DEFAULT 0"),
                    ("billing_provider", "TEXT"),
                    ("billing_base_url", "TEXT"),
                    ("billing_mode", "TEXT"),
                    ("estimated_cost_usd", "REAL"),
                    ("actual_cost_usd", "REAL"),
                    ("cost_status", "TEXT"),
                    ("cost_source", "TEXT"),
                    ("pricing_version", "TEXT"),
                ]
                for name, column_type in new_columns:
                    try:
                        # name and column_type come from the hardcoded tuple above,
                        # not user input. Double-quote identifier escaping is applied
                        # as defense-in-depth; SQLite DDL cannot be parameterized.
                        safe_name = name.replace('"', '""')
                        cursor.execute(f'ALTER TABLE sessions ADD COLUMN "{safe_name}" {column_type}')
                    except sqlite3.OperationalError:
                        pass
                cursor.execute("UPDATE schema_version SET version = 5")
            if current_version < 6:
                # v6: add reasoning columns to messages table — preserves assistant
                # reasoning text and structured reasoning_details across gateway
                # session turns.  Without these, reasoning chains are lost on
                # session reload, breaking multi-turn reasoning continuity for
                # providers that replay reasoning (OpenRouter, OpenAI, Nous).
                for col_name, col_type in [
                    ("reasoning", "TEXT"),
                    ("reasoning_details", "TEXT"),
                    ("codex_reasoning_items", "TEXT"),
                ]:
                    try:
                        safe = col_name.replace('"', '""')
                        cursor.execute(
                            f'ALTER TABLE messages ADD COLUMN "{safe}" {col_type}'
                        )
                    except sqlite3.OperationalError:
                        pass  # Column already exists
                cursor.execute("UPDATE schema_version SET version = 6")
            if current_version < 7:
                new_episode_columns = [
                    ("kind", "TEXT DEFAULT 'event'"),
                    ("source_kind", "TEXT DEFAULT 'turn_capture'"),
                    ("ref_count", "INTEGER DEFAULT 1"),
                    ("last_reinforced_at", "REAL"),
                    ("last_recalled_at", "REAL"),
                    ("consolidated_at", "REAL"),
                ]
                for name, column_type in new_episode_columns:
                    try:
                        safe_name = name.replace('"', '""')
                        cursor.execute(f'ALTER TABLE episodes ADD COLUMN "{safe_name}" {column_type}')
                    except sqlite3.OperationalError:
                        pass
                cursor.execute("UPDATE schema_version SET version = 7")
            if current_version < 8:
                new_episode_columns = [
                    ("witness_snippets", "TEXT"),
                ]
                for name, column_type in new_episode_columns:
                    try:
                        safe_name = name.replace('"', '""')
                        cursor.execute(f'ALTER TABLE episodes ADD COLUMN "{safe_name}" {column_type}')
                    except sqlite3.OperationalError:
                        pass
                cursor.executescript(SEMANTIC_MEMORY_SQL)
                cursor.execute("UPDATE schema_version SET version = 8")

        # Unique title index — always ensure it exists (safe to run after migrations
        # since the title column is guaranteed to exist at this point)
        try:
            cursor.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_sessions_title_unique "
                "ON sessions(title) WHERE title IS NOT NULL"
            )
        except sqlite3.OperationalError:
            pass  # Index already exists

        # FTS5 setup (separate because CREATE VIRTUAL TABLE can't be in executescript with IF NOT EXISTS reliably)
        try:
            cursor.execute("SELECT * FROM messages_fts LIMIT 0")
        except sqlite3.OperationalError:
            cursor.executescript(FTS_SQL)

        try:
            cursor.execute("SELECT * FROM episodes_fts LIMIT 0")
        except sqlite3.OperationalError:
            cursor.executescript(EPISODES_FTS_SQL)

        cursor.executescript(EPISODES_INDEX_SQL)

        try:
            cursor.execute("SELECT * FROM semantic_facts_fts LIMIT 0")
        except sqlite3.OperationalError:
            cursor.executescript(SEMANTIC_FACTS_FTS_SQL)

        self._conn.commit()

    def close(self):
        """Close the database connection."""
        with self._lock:
            if self._conn:
                self._conn.close()
                self._conn = None

    # =========================================================================
    # Session lifecycle
    # =========================================================================

    def create_session(
        self,
        session_id: str,
        source: str,
        model: str = None,
        model_config: Dict[str, Any] = None,
        system_prompt: str = None,
        user_id: str = None,
        parent_session_id: str = None,
    ) -> str:
        """Create a new session record. Returns the session_id."""
        with self._lock:
            self._conn.execute(
                """INSERT OR IGNORE INTO sessions (id, source, user_id, model, model_config,
                   system_prompt, parent_session_id, started_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    source,
                    user_id,
                    model,
                    json.dumps(model_config) if model_config else None,
                    system_prompt,
                    parent_session_id,
                    time.time(),
                ),
            )
            self._conn.commit()
        return session_id

    def end_session(self, session_id: str, end_reason: str) -> None:
        """Mark a session as ended."""
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET ended_at = ?, end_reason = ? WHERE id = ?",
                (time.time(), end_reason, session_id),
            )
            self._conn.commit()

    def update_system_prompt(self, session_id: str, system_prompt: str) -> None:
        """Store the full assembled system prompt snapshot."""
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET system_prompt = ? WHERE id = ?",
                (system_prompt, session_id),
            )
            self._conn.commit()

    def update_token_counts(
        self,
        session_id: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        model: str = None,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
        reasoning_tokens: int = 0,
        estimated_cost_usd: Optional[float] = None,
        actual_cost_usd: Optional[float] = None,
        cost_status: Optional[str] = None,
        cost_source: Optional[str] = None,
        pricing_version: Optional[str] = None,
        billing_provider: Optional[str] = None,
        billing_base_url: Optional[str] = None,
        billing_mode: Optional[str] = None,
    ) -> None:
        """Increment token counters and backfill model if not already set."""
        with self._lock:
            self._conn.execute(
                """UPDATE sessions SET
                   input_tokens = input_tokens + ?,
                   output_tokens = output_tokens + ?,
                   cache_read_tokens = cache_read_tokens + ?,
                   cache_write_tokens = cache_write_tokens + ?,
                   reasoning_tokens = reasoning_tokens + ?,
                   estimated_cost_usd = COALESCE(estimated_cost_usd, 0) + COALESCE(?, 0),
                   actual_cost_usd = CASE
                       WHEN ? IS NULL THEN actual_cost_usd
                       ELSE COALESCE(actual_cost_usd, 0) + ?
                   END,
                   cost_status = COALESCE(?, cost_status),
                   cost_source = COALESCE(?, cost_source),
                   pricing_version = COALESCE(?, pricing_version),
                   billing_provider = COALESCE(billing_provider, ?),
                   billing_base_url = COALESCE(billing_base_url, ?),
                   billing_mode = COALESCE(billing_mode, ?),
                   model = COALESCE(model, ?)
                   WHERE id = ?""",
                (
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_write_tokens,
                    reasoning_tokens,
                    estimated_cost_usd,
                    actual_cost_usd,
                    actual_cost_usd,
                    cost_status,
                    cost_source,
                    pricing_version,
                    billing_provider,
                    billing_base_url,
                    billing_mode,
                    model,
                    session_id,
                ),
            )
            self._conn.commit()

    def ensure_session(
        self,
        session_id: str,
        source: str = "unknown",
        model: str = None,
    ) -> None:
        """Ensure a session row exists, creating it with minimal metadata if absent.

        Used by _flush_messages_to_session_db to recover from a failed
        create_session() call (e.g. transient SQLite lock at agent startup).
        INSERT OR IGNORE is safe to call even when the row already exists.
        """
        with self._lock:
            self._conn.execute(
                """INSERT OR IGNORE INTO sessions
                   (id, source, model, started_at)
                   VALUES (?, ?, ?, ?)""",
                (session_id, source, model, time.time()),
            )
            self._conn.commit()

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get a session by ID."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT * FROM sessions WHERE id = ?", (session_id,)
            )
            row = cursor.fetchone()
        return dict(row) if row else None

    def resolve_session_id(self, session_id_or_prefix: str) -> Optional[str]:
        """Resolve an exact or uniquely prefixed session ID to the full ID.

        Returns the exact ID when it exists. Otherwise treats the input as a
        prefix and returns the single matching session ID if the prefix is
        unambiguous. Returns None for no matches or ambiguous prefixes.
        """
        exact = self.get_session(session_id_or_prefix)
        if exact:
            return exact["id"]

        escaped = (
            session_id_or_prefix
            .replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        with self._lock:
            cursor = self._conn.execute(
                "SELECT id FROM sessions WHERE id LIKE ? ESCAPE '\\' ORDER BY started_at DESC LIMIT 2",
                (f"{escaped}%",),
            )
            matches = [row["id"] for row in cursor.fetchall()]
        if len(matches) == 1:
            return matches[0]
        return None

    # Maximum length for session titles
    MAX_TITLE_LENGTH = 100

    @staticmethod
    def sanitize_title(title: Optional[str]) -> Optional[str]:
        """Validate and sanitize a session title.

        - Strips leading/trailing whitespace
        - Removes ASCII control characters (0x00-0x1F, 0x7F) and problematic
          Unicode control chars (zero-width, RTL/LTR overrides, etc.)
        - Collapses internal whitespace runs to single spaces
        - Normalizes empty/whitespace-only strings to None
        - Enforces MAX_TITLE_LENGTH

        Returns the cleaned title string or None.
        Raises ValueError if the title exceeds MAX_TITLE_LENGTH after cleaning.
        """
        if not title:
            return None

        # Remove ASCII control characters (0x00-0x1F, 0x7F) but keep
        # whitespace chars (\t=0x09, \n=0x0A, \r=0x0D) so they can be
        # normalized to spaces by the whitespace collapsing step below
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', title)

        # Remove problematic Unicode control characters:
        # - Zero-width chars (U+200B-U+200F, U+FEFF)
        # - Directional overrides (U+202A-U+202E, U+2066-U+2069)
        # - Object replacement (U+FFFC), interlinear annotation (U+FFF9-U+FFFB)
        cleaned = re.sub(
            r'[\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff\ufffc\ufff9-\ufffb]',
            '', cleaned,
        )

        # Collapse internal whitespace runs and strip
        cleaned = re.sub(r'\s+', ' ', cleaned).strip()

        if not cleaned:
            return None

        if len(cleaned) > SessionDB.MAX_TITLE_LENGTH:
            raise ValueError(
                f"Title too long ({len(cleaned)} chars, max {SessionDB.MAX_TITLE_LENGTH})"
            )

        return cleaned

    def set_session_title(self, session_id: str, title: str) -> bool:
        """Set or update a session's title.

        Returns True if session was found and title was set.
        Raises ValueError if title is already in use by another session,
        or if the title fails validation (too long, invalid characters).
        Empty/whitespace-only strings are normalized to None (clearing the title).
        """
        title = self.sanitize_title(title)
        with self._lock:
            if title:
                # Check uniqueness (allow the same session to keep its own title)
                cursor = self._conn.execute(
                    "SELECT id FROM sessions WHERE title = ? AND id != ?",
                    (title, session_id),
                )
                conflict = cursor.fetchone()
                if conflict:
                    raise ValueError(
                        f"Title '{title}' is already in use by session {conflict['id']}"
                    )
            cursor = self._conn.execute(
                "UPDATE sessions SET title = ? WHERE id = ?",
                (title, session_id),
            )
            self._conn.commit()
            rowcount = cursor.rowcount
        return rowcount > 0

    def get_session_title(self, session_id: str) -> Optional[str]:
        """Get the title for a session, or None."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT title FROM sessions WHERE id = ?", (session_id,)
            )
            row = cursor.fetchone()
        return row["title"] if row else None

    def get_session_by_title(self, title: str) -> Optional[Dict[str, Any]]:
        """Look up a session by exact title. Returns session dict or None."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT * FROM sessions WHERE title = ?", (title,)
            )
            row = cursor.fetchone()
        return dict(row) if row else None

    def resolve_session_by_title(self, title: str) -> Optional[str]:
        """Resolve a title to a session ID, preferring the latest in a lineage.

        If the exact title exists, returns that session's ID.
        If not, searches for "title #N" variants and returns the latest one.
        If the exact title exists AND numbered variants exist, returns the
        latest numbered variant (the most recent continuation).
        """
        # First try exact match
        exact = self.get_session_by_title(title)

        # Also search for numbered variants: "title #2", "title #3", etc.
        # Escape SQL LIKE wildcards (%, _) in the title to prevent false matches
        escaped = title.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            cursor = self._conn.execute(
                "SELECT id, title, started_at FROM sessions "
                "WHERE title LIKE ? ESCAPE '\\' ORDER BY started_at DESC",
                (f"{escaped} #%",),
            )
            numbered = cursor.fetchall()

        if numbered:
            # Return the most recent numbered variant
            return numbered[0]["id"]
        elif exact:
            return exact["id"]
        return None

    def get_next_title_in_lineage(self, base_title: str) -> str:
        """Generate the next title in a lineage (e.g., "my session" → "my session #2").

        Strips any existing " #N" suffix to find the base name, then finds
        the highest existing number and increments.
        """
        # Strip existing #N suffix to find the true base
        match = re.match(r'^(.*?) #(\d+)$', base_title)
        if match:
            base = match.group(1)
        else:
            base = base_title

        # Find all existing numbered variants
        # Escape SQL LIKE wildcards (%, _) in the base to prevent false matches
        escaped = base.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        with self._lock:
            cursor = self._conn.execute(
                "SELECT title FROM sessions WHERE title = ? OR title LIKE ? ESCAPE '\\'",
                (base, f"{escaped} #%"),
            )
            existing = [row["title"] for row in cursor.fetchall()]

        if not existing:
            return base  # No conflict, use the base name as-is

        # Find the highest number
        max_num = 1  # The unnumbered original counts as #1
        for t in existing:
            m = re.match(r'^.* #(\d+)$', t)
            if m:
                max_num = max(max_num, int(m.group(1)))

        return f"{base} #{max_num + 1}"

    def list_sessions_rich(
        self,
        source: str = None,
        exclude_sources: List[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """List sessions with preview (first user message) and last active timestamp.

        Returns dicts with keys: id, source, model, title, started_at, ended_at,
        message_count, preview (first 60 chars of first user message),
        last_active (timestamp of last message).

        Uses a single query with correlated subqueries instead of N+2 queries.
        """
        where_clauses = []
        params = []

        if source:
            where_clauses.append("s.source = ?")
            params.append(source)
        if exclude_sources:
            placeholders = ",".join("?" for _ in exclude_sources)
            where_clauses.append(f"s.source NOT IN ({placeholders})")
            params.extend(exclude_sources)

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        query = f"""
            SELECT s.*,
                COALESCE(
                    (SELECT SUBSTR(REPLACE(REPLACE(m.content, X'0A', ' '), X'0D', ' '), 1, 63)
                     FROM messages m
                     WHERE m.session_id = s.id AND m.role = 'user' AND m.content IS NOT NULL
                     ORDER BY m.timestamp, m.id LIMIT 1),
                    ''
                ) AS _preview_raw,
                COALESCE(
                    (SELECT MAX(m2.timestamp) FROM messages m2 WHERE m2.session_id = s.id),
                    s.started_at
                ) AS last_active
            FROM sessions s
            {where_sql}
            ORDER BY s.started_at DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])
        with self._lock:
            cursor = self._conn.execute(query, params)
            rows = cursor.fetchall()
        sessions = []
        for row in rows:
            s = dict(row)
            # Build the preview from the raw substring
            raw = s.pop("_preview_raw", "").strip()
            if raw:
                text = raw[:60]
                s["preview"] = text + ("..." if len(raw) > 60 else "")
            else:
                s["preview"] = ""
            sessions.append(s)

        return sessions

    # =========================================================================
    # Message storage
    # =========================================================================

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str = None,
        tool_name: str = None,
        tool_calls: Any = None,
        tool_call_id: str = None,
        token_count: int = None,
        finish_reason: str = None,
        reasoning: str = None,
        reasoning_details: Any = None,
        codex_reasoning_items: Any = None,
    ) -> int:
        """
        Append a message to a session. Returns the message row ID.

        Also increments the session's message_count (and tool_call_count
        if role is 'tool' or tool_calls is present).
        """
        with self._lock:
            # Serialize structured fields to JSON for storage
            reasoning_details_json = (
                json.dumps(reasoning_details)
                if reasoning_details else None
            )
            codex_items_json = (
                json.dumps(codex_reasoning_items)
                if codex_reasoning_items else None
            )
            cursor = self._conn.execute(
                """INSERT INTO messages (session_id, role, content, tool_call_id,
                   tool_calls, tool_name, timestamp, token_count, finish_reason,
                   reasoning, reasoning_details, codex_reasoning_items)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session_id,
                    role,
                    content,
                    tool_call_id,
                    json.dumps(tool_calls) if tool_calls else None,
                    tool_name,
                    time.time(),
                    token_count,
                    finish_reason,
                    reasoning,
                    reasoning_details_json,
                    codex_items_json,
                ),
            )
            msg_id = cursor.lastrowid

            # Update counters
            # Count actual tool calls from the tool_calls list (not from tool responses).
            # A single assistant message can contain multiple parallel tool calls.
            num_tool_calls = 0
            if tool_calls is not None:
                num_tool_calls = len(tool_calls) if isinstance(tool_calls, list) else 1
            if num_tool_calls > 0:
                self._conn.execute(
                    """UPDATE sessions SET message_count = message_count + 1,
                       tool_call_count = tool_call_count + ? WHERE id = ?""",
                    (num_tool_calls, session_id),
                )
            else:
                self._conn.execute(
                    "UPDATE sessions SET message_count = message_count + 1 WHERE id = ?",
                    (session_id,),
                )

            self._conn.commit()
        return msg_id

    def get_messages(self, session_id: str) -> List[Dict[str, Any]]:
        """Load all messages for a session, ordered by timestamp."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT * FROM messages WHERE session_id = ? ORDER BY timestamp, id",
                (session_id,),
            )
            rows = cursor.fetchall()
        result = []
        for row in rows:
            msg = dict(row)
            if msg.get("tool_calls"):
                try:
                    msg["tool_calls"] = json.loads(msg["tool_calls"])
                except (json.JSONDecodeError, TypeError):
                    pass
            result.append(msg)
        return result

    def get_messages_as_conversation(self, session_id: str) -> List[Dict[str, Any]]:
        """
        Load messages in the OpenAI conversation format (role + content dicts).
        Used by the gateway to restore conversation history.
        """
        with self._lock:
            cursor = self._conn.execute(
                "SELECT role, content, tool_call_id, tool_calls, tool_name, "
                "reasoning, reasoning_details, codex_reasoning_items "
                "FROM messages WHERE session_id = ? ORDER BY timestamp, id",
                (session_id,),
            )
            rows = cursor.fetchall()
        messages = []
        for row in rows:
            msg = {"role": row["role"], "content": row["content"]}
            if row["tool_call_id"]:
                msg["tool_call_id"] = row["tool_call_id"]
            if row["tool_name"]:
                msg["tool_name"] = row["tool_name"]
            if row["tool_calls"]:
                try:
                    msg["tool_calls"] = json.loads(row["tool_calls"])
                except (json.JSONDecodeError, TypeError):
                    pass
            # Restore reasoning fields on assistant messages so providers
            # that replay reasoning (OpenRouter, OpenAI, Nous) receive
            # coherent multi-turn reasoning context.
            if row["role"] == "assistant":
                if row["reasoning"]:
                    msg["reasoning"] = row["reasoning"]
                if row["reasoning_details"]:
                    try:
                        msg["reasoning_details"] = json.loads(row["reasoning_details"])
                    except (json.JSONDecodeError, TypeError):
                        pass
                if row["codex_reasoning_items"]:
                    try:
                        msg["codex_reasoning_items"] = json.loads(row["codex_reasoning_items"])
                    except (json.JSONDecodeError, TypeError):
                        pass
            messages.append(msg)
        return messages

    def get_messages_by_ids(self, message_ids: List[int]) -> List[Dict[str, Any]]:
        """Fetch message rows by ID, preserving the caller's requested order."""
        clean_ids: list[int] = []
        seen: set[int] = set()
        for value in message_ids or []:
            try:
                msg_id = int(value)
            except (TypeError, ValueError):
                continue
            if msg_id in seen:
                continue
            seen.add(msg_id)
            clean_ids.append(msg_id)
        if not clean_ids:
            return []

        placeholders = ",".join("?" for _ in clean_ids)
        with self._lock:
            cursor = self._conn.execute(
                f"SELECT * FROM messages WHERE id IN ({placeholders})",
                clean_ids,
            )
            rows = [dict(row) for row in cursor.fetchall()]
        row_map = {int(row["id"]): row for row in rows if row.get("id") is not None}
        ordered: list[Dict[str, Any]] = []
        for msg_id in clean_ids:
            row = row_map.get(msg_id)
            if row is not None:
                ordered.append(row)
        return ordered

    # =========================================================================
    # Episode memory
    # =========================================================================

    def add_episode(
        self,
        *,
        fingerprint: str,
        source: str,
        summary: str,
        excerpt: str,
        search_text: str,
        started_at: float,
        ended_at: float,
        session_id: str = None,
        user_id: str = None,
        kind: str = "event",
        source_kind: str = "turn_capture",
        witness_snippets: List[str] | None = None,
        tags: List[str] | None = None,
        source_message_ids: List[int] | None = None,
        salience: int = 0,
        consolidated_at: float | None = None,
    ) -> Optional[int]:
        """Insert an episodic memory if it does not already exist."""
        if not fingerprint or not source or not summary or not search_text:
            return None

        now_ts = time.time()
        clean_witnesses = [
            str(snippet).strip()
            for snippet in (witness_snippets or [])
            if str(snippet).strip()
        ]
        clean_tags = [str(tag).strip() for tag in (tags or []) if str(tag).strip()]
        clean_ids = []
        for value in source_message_ids or []:
            try:
                clean_ids.append(int(value))
            except (TypeError, ValueError):
                continue
        with self._lock:
            cursor = self._conn.execute(
                """INSERT OR IGNORE INTO episodes (
                       fingerprint, session_id, source, user_id, kind, source_kind,
                       summary, excerpt, witness_snippets, tags, source_message_ids, search_text, salience,
                       ref_count, last_reinforced_at, last_recalled_at, consolidated_at,
                       started_at, ended_at, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    fingerprint,
                    session_id,
                    source,
                    user_id,
                    kind,
                    source_kind,
                    summary,
                    excerpt,
                    json.dumps(clean_witnesses) if clean_witnesses else None,
                    json.dumps(clean_tags) if clean_tags else None,
                    json.dumps(clean_ids) if clean_ids else None,
                    search_text,
                    int(salience or 0),
                    1,
                    now_ts,
                    None,
                    consolidated_at,
                    float(started_at),
                    float(ended_at),
                    now_ts,
                    now_ts,
                ),
            )
            self._conn.commit()
            if cursor.rowcount == 0:
                existing_row = self._conn.execute(
                    """SELECT id, summary, excerpt, witness_snippets, tags, source_message_ids, search_text,
                              salience, ended_at, ref_count, consolidated_at
                       FROM episodes WHERE fingerprint = ?""",
                    (fingerprint,),
                ).fetchone()
                if existing_row:
                    existing = dict(existing_row)
                    try:
                        existing_witnesses = json.loads(existing.get("witness_snippets") or "[]")
                    except (json.JSONDecodeError, TypeError):
                        existing_witnesses = []
                    try:
                        existing_tags = json.loads(existing.get("tags") or "[]")
                    except (json.JSONDecodeError, TypeError):
                        existing_tags = []
                    try:
                        existing_ids = json.loads(existing.get("source_message_ids") or "[]")
                    except (json.JSONDecodeError, TypeError):
                        existing_ids = []
                    merged_witnesses = list(
                        dict.fromkeys(
                            [
                                str(snippet).strip()
                                for snippet in existing_witnesses + clean_witnesses
                                if str(snippet).strip()
                            ]
                        )
                    )[:4]
                    merged_tags = list(dict.fromkeys([str(tag).strip() for tag in existing_tags + clean_tags if str(tag).strip()]))
                    merged_ids = []
                    for value in existing_ids + clean_ids:
                        try:
                            merged_ids.append(int(value))
                        except (TypeError, ValueError):
                            continue
                    merged_ids = list(dict.fromkeys(merged_ids))
                    merged_search_parts = [
                        str(existing.get("search_text") or "").strip(),
                        str(search_text or "").strip(),
                    ]
                    merged_search_text = re.sub(r"\s+", " ", " ".join(part for part in merged_search_parts if part)).strip()
                    if len(merged_search_text) > 2400:
                        merged_search_text = merged_search_text[:2400].rstrip()
                    merged_summary = summary if len(summary or "") > len(existing.get("summary") or "") else existing.get("summary")
                    merged_excerpt = excerpt if len(excerpt or "") > len(existing.get("excerpt") or "") else existing.get("excerpt")
                    merged_consolidated_at = existing.get("consolidated_at")
                    if merged_consolidated_at is None:
                        merged_consolidated_at = consolidated_at
                    self._conn.execute(
                        """UPDATE episodes
                           SET session_id = COALESCE(session_id, ?),
                               user_id = COALESCE(user_id, ?),
                               kind = COALESCE(kind, ?),
                               source_kind = COALESCE(source_kind, ?),
                               summary = ?,
                               excerpt = ?,
                               witness_snippets = ?,
                               tags = ?,
                               source_message_ids = ?,
                               search_text = ?,
                               salience = MAX(salience, ?),
                               ended_at = MAX(ended_at, ?),
                               updated_at = ?,
                               ref_count = COALESCE(ref_count, 1) + 1,
                               last_reinforced_at = ?,
                               consolidated_at = ?
                           WHERE fingerprint = ?""",
                        (
                            session_id,
                            user_id,
                            kind,
                            source_kind,
                            merged_summary,
                            merged_excerpt,
                            json.dumps(merged_witnesses) if merged_witnesses else None,
                            json.dumps(merged_tags) if merged_tags else None,
                            json.dumps(merged_ids) if merged_ids else None,
                            merged_search_text,
                            int(salience or 0),
                            float(ended_at),
                            now_ts,
                            now_ts,
                            merged_consolidated_at,
                            fingerprint,
                        ),
                    )
                    self._conn.commit()
                return None
            row_id = cursor.lastrowid
        return int(row_id) if row_id else None

    def search_episodes(
        self,
        query: str,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        limit: int = 10,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Search stored episodic memories via FTS5."""
        if not query or not query.strip():
            return []

        query = self._sanitize_fts5_query(query)
        if not query:
            return []

        where_clauses = ["episodes_fts MATCH ?"]
        params: list = [query]

        if source_filter is not None:
            placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"e.source IN ({placeholders})")
            params.extend(source_filter)

        if user_id_filter is not None:
            where_clauses.append("e.user_id = ?")
            params.append(user_id_filter)

        where_sql = " AND ".join(where_clauses)
        params.extend([limit, offset])

        sql = f"""
            SELECT
                e.id,
                e.fingerprint,
                e.session_id,
                e.source,
                e.user_id,
                e.kind,
                e.source_kind,
                e.summary,
                e.excerpt,
                e.witness_snippets,
                e.tags,
                e.source_message_ids,
                e.salience,
                e.ref_count,
                e.last_reinforced_at,
                e.last_recalled_at,
                e.consolidated_at,
                e.started_at,
                e.ended_at,
                snippet(episodes_fts, 0, '>>>', '<<<', '...', 24) AS snippet
            FROM episodes_fts
            JOIN episodes e ON e.id = episodes_fts.rowid
            WHERE {where_sql}
            ORDER BY rank, e.salience DESC, e.ended_at DESC
            LIMIT ? OFFSET ?
        """

        with self._lock:
            try:
                cursor = self._conn.execute(sql, params)
            except sqlite3.OperationalError:
                return []
            rows = [dict(row) for row in cursor.fetchall()]

        for row in rows:
            for key in ("witness_snippets", "tags", "source_message_ids"):
                if row.get(key):
                    try:
                        row[key] = json.loads(row[key])
                    except (json.JSONDecodeError, TypeError):
                        pass
        return rows

    def list_episodes(
        self,
        *,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        kind_filter: str = None,
        since_ts: float | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """List stored episodes with optional filtering."""
        where_clauses = ["1=1"]
        params: list[Any] = []

        if source_filter is not None:
            placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"source IN ({placeholders})")
            params.extend(source_filter)

        if user_id_filter is not None:
            where_clauses.append("user_id = ?")
            params.append(user_id_filter)

        if kind_filter is not None:
            where_clauses.append("kind = ?")
            params.append(kind_filter)

        if since_ts is not None:
            where_clauses.append("ended_at >= ?")
            params.append(float(since_ts))

        params.extend([limit, offset])
        sql = f"""
            SELECT
                id, fingerprint, session_id, source, user_id, kind, source_kind,
                summary, excerpt, witness_snippets, tags, source_message_ids, search_text, salience,
                ref_count, last_reinforced_at, last_recalled_at, consolidated_at,
                started_at, ended_at, created_at, updated_at
            FROM episodes
            WHERE {" AND ".join(where_clauses)}
            ORDER BY ended_at DESC, salience DESC
            LIMIT ? OFFSET ?
        """

        with self._lock:
            cursor = self._conn.execute(sql, params)
            rows = [dict(row) for row in cursor.fetchall()]

        for row in rows:
            for key in ("witness_snippets", "tags", "source_message_ids"):
                if row.get(key):
                    try:
                        row[key] = json.loads(row[key])
                    except (json.JSONDecodeError, TypeError):
                        pass
        return rows

    def mark_episode_recalled(self, episode_id: int, at: float | None = None) -> bool:
        """Record that an episode was surfaced to the model."""
        if episode_id is None:
            return False
        recall_ts = float(at or time.time())
        with self._lock:
            cursor = self._conn.execute(
                """UPDATE episodes
                   SET last_recalled_at = ?, updated_at = ?
                   WHERE id = ?""",
                (recall_ts, recall_ts, int(episode_id)),
            )
            self._conn.commit()
        return cursor.rowcount > 0

    def prune_stale_episodes(
        self,
        *,
        older_than_days: int = 45,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        kind_filter: str = "event",
        max_salience: int = 35,
        max_ref_count: int = 1,
        recall_grace_days: int = 21,
    ) -> int:
        """Delete weak old episodic memories that have not been revisited."""
        cutoff_ts = time.time() - (older_than_days * 86_400)
        recall_cutoff_ts = time.time() - (recall_grace_days * 86_400)

        where_clauses = [
            "ended_at < ?",
            "COALESCE(salience, 0) <= ?",
            "COALESCE(ref_count, 1) <= ?",
            "consolidated_at IS NULL",
            "(last_recalled_at IS NULL OR last_recalled_at < ?)",
        ]
        params: list[Any] = [cutoff_ts, int(max_salience), int(max_ref_count), recall_cutoff_ts]

        if source_filter is not None:
            placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"source IN ({placeholders})")
            params.extend(source_filter)

        if user_id_filter is not None:
            where_clauses.append("user_id = ?")
            params.append(user_id_filter)

        if kind_filter is not None:
            where_clauses.append("kind = ?")
            params.append(kind_filter)

        with self._lock:
            cursor = self._conn.execute(
                f"DELETE FROM episodes WHERE {' AND '.join(where_clauses)}",
                params,
            )
            self._conn.commit()
        return int(cursor.rowcount or 0)

    # =========================================================================
    # Semantic memory
    # =========================================================================

    def _get_or_create_semantic_scope(
        self,
        *,
        label: str,
        source: str,
        user_id: str | None,
        current_turn: int = 0,
    ) -> int:
        """Return an active semantic scope row for the source/user/topic."""
        clean_label = str(label or "").strip().lower()
        if not clean_label:
            clean_label = "general"
        clean_source = str(source or "").strip() or "unknown"
        clean_user = str(user_id).strip() if user_id is not None and str(user_id).strip() else None
        now_ts = time.time()

        row = self._conn.execute(
            """SELECT id FROM semantic_scopes
               WHERE source = ? AND label = ? AND COALESCE(user_id, '') = COALESCE(?, '')
               LIMIT 1""",
            (clean_source, clean_label, clean_user),
        ).fetchone()
        if row:
            scope_id = int(row["id"])
            self._conn.execute(
                """UPDATE semantic_scopes
                   SET status = 'active',
                       last_active_turn = MAX(COALESCE(last_active_turn, 0), ?),
                       updated_at = ?
                   WHERE id = ?""",
                (int(current_turn or 0), now_ts, scope_id),
            )
            return scope_id

        cursor = self._conn.execute(
            """INSERT INTO semantic_scopes
               (label, source, user_id, status, last_active_turn, created_at, updated_at)
               VALUES (?, ?, ?, 'active', ?, ?, ?)""",
            (clean_label, clean_source, clean_user, int(current_turn or 0), now_ts, now_ts),
        )
        return int(cursor.lastrowid)

    def add_semantic_fact(
        self,
        *,
        fingerprint: str,
        source: str,
        fact_type: str,
        target: str,
        content: str,
        search_text: str,
        user_id: str | None = None,
        scope_label: str | None = None,
        source_episode_ids: List[int] | None = None,
        source_message_ids: List[int] | None = None,
        salience: int = 0,
        current_turn: int = 0,
    ) -> Optional[int]:
        """Insert or reinforce a typed semantic memory fact."""
        if not fingerprint or not source or not fact_type or not target or not content or not search_text:
            return None

        clean_source = str(source).strip()
        clean_user = str(user_id).strip() if user_id is not None and str(user_id).strip() else None
        clean_type = str(fact_type).strip().lower()
        clean_target = str(target).strip()
        clean_content = str(content).strip()
        clean_search = re.sub(r"\s+", " ", str(search_text).strip())
        if not clean_target or not clean_content or not clean_search:
            return None

        clean_episode_ids: list[int] = []
        for value in source_episode_ids or []:
            try:
                clean_episode_ids.append(int(value))
            except (TypeError, ValueError):
                continue
        clean_message_ids: list[int] = []
        for value in source_message_ids or []:
            try:
                clean_message_ids.append(int(value))
            except (TypeError, ValueError):
                continue

        now_ts = time.time()
        with self._lock:
            scope_id = self._get_or_create_semantic_scope(
                label=scope_label or clean_target,
                source=clean_source,
                user_id=clean_user,
                current_turn=current_turn,
            )
            cursor = self._conn.execute(
                """INSERT OR IGNORE INTO semantic_facts (
                       fingerprint, scope_id, source, user_id, fact_type, target, content,
                       status, salience, ref_count, last_reinforced_at, last_recalled_at,
                       source_episode_ids, source_message_ids, search_text, created_at, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, 'hot', ?, 1, ?, NULL, ?, ?, ?, ?, ?)""",
                (
                    fingerprint,
                    scope_id,
                    clean_source,
                    clean_user,
                    clean_type,
                    clean_target,
                    clean_content,
                    int(salience or 0),
                    now_ts,
                    json.dumps(list(dict.fromkeys(clean_episode_ids))) if clean_episode_ids else None,
                    json.dumps(list(dict.fromkeys(clean_message_ids))) if clean_message_ids else None,
                    clean_search,
                    now_ts,
                    now_ts,
                ),
            )
            if cursor.rowcount == 0:
                existing_row = self._conn.execute(
                    """SELECT id, scope_id, content, source_episode_ids, source_message_ids,
                              salience, ref_count, search_text
                       FROM semantic_facts WHERE fingerprint = ?""",
                    (fingerprint,),
                ).fetchone()
                if not existing_row:
                    self._conn.commit()
                    return None
                existing = dict(existing_row)
                try:
                    existing_episode_ids = json.loads(existing.get("source_episode_ids") or "[]")
                except (json.JSONDecodeError, TypeError):
                    existing_episode_ids = []
                try:
                    existing_message_ids = json.loads(existing.get("source_message_ids") or "[]")
                except (json.JSONDecodeError, TypeError):
                    existing_message_ids = []
                merged_episode_ids = list(dict.fromkeys(existing_episode_ids + clean_episode_ids))
                merged_message_ids = list(dict.fromkeys(existing_message_ids + clean_message_ids))
                merged_search = re.sub(
                    r"\s+",
                    " ",
                    " ".join(part for part in [str(existing.get("search_text") or ""), clean_search] if part),
                ).strip()
                self._conn.execute(
                    """UPDATE semantic_facts
                       SET scope_id = ?,
                           content = ?,
                           status = 'hot',
                           salience = MAX(salience, ?),
                           ref_count = COALESCE(ref_count, 1) + 1,
                           last_reinforced_at = ?,
                           source_episode_ids = ?,
                           source_message_ids = ?,
                           search_text = ?,
                           updated_at = ?
                       WHERE fingerprint = ?""",
                    (
                        scope_id,
                        clean_content if len(clean_content) >= len(str(existing.get("content") or "")) else existing.get("content"),
                        int(salience or 0),
                        now_ts,
                        json.dumps(merged_episode_ids) if merged_episode_ids else None,
                        json.dumps(merged_message_ids) if merged_message_ids else None,
                        merged_search,
                        now_ts,
                        fingerprint,
                    ),
                )
                row_id = int(existing["id"])
            else:
                row_id = int(cursor.lastrowid)
            self._conn.commit()
        return row_id

    def search_semantic_facts(
        self,
        query: str,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        limit: int = 8,
        offset: int = 0,
        status_filter: List[str] | None = None,
    ) -> List[Dict[str, Any]]:
        """Search typed semantic facts via FTS."""
        if not query or not query.strip():
            return []

        safe_query = self._sanitize_fts5_query(query)
        if not safe_query:
            return []

        where_clauses = ["semantic_facts_fts MATCH ?"]
        params: list[Any] = [safe_query]

        if source_filter is not None:
            placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"f.source IN ({placeholders})")
            params.extend(source_filter)

        if user_id_filter is not None:
            where_clauses.append("f.user_id = ?")
            params.append(user_id_filter)

        if status_filter is not None:
            placeholders = ",".join("?" for _ in status_filter)
            where_clauses.append(f"f.status IN ({placeholders})")
            params.extend(status_filter)

        sql = f"""
            SELECT
                f.id, f.fingerprint, f.scope_id, f.source, f.user_id, f.fact_type, f.target,
                f.content, f.status, f.salience, f.ref_count, f.last_reinforced_at,
                f.last_recalled_at, f.source_episode_ids, f.source_message_ids,
                f.search_text, f.created_at, f.updated_at,
                s.label AS scope_label,
                snippet(semantic_facts_fts, 0, '>>>', '<<<', '...', 20) AS snippet
            FROM semantic_facts_fts
            JOIN semantic_facts f ON f.id = semantic_facts_fts.rowid
            LEFT JOIN semantic_scopes s ON s.id = f.scope_id
            WHERE {" AND ".join(where_clauses)}
            ORDER BY CASE f.status WHEN 'hot' THEN 0 ELSE 1 END, rank, f.salience DESC, f.updated_at DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])

        with self._lock:
            try:
                cursor = self._conn.execute(sql, params)
            except sqlite3.OperationalError:
                return []
            rows = [dict(row) for row in cursor.fetchall()]

        for row in rows:
            for key in ("source_episode_ids", "source_message_ids"):
                if row.get(key):
                    try:
                        row[key] = json.loads(row[key])
                    except (json.JSONDecodeError, TypeError):
                        pass
        return rows

    def list_semantic_facts(
        self,
        *,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        status_filter: List[str] | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """List semantic facts with optional source/user/status filters."""
        where_clauses = ["1=1"]
        params: list[Any] = []

        if source_filter is not None:
            placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"f.source IN ({placeholders})")
            params.extend(source_filter)
        if user_id_filter is not None:
            where_clauses.append("f.user_id = ?")
            params.append(user_id_filter)
        if status_filter is not None:
            placeholders = ",".join("?" for _ in status_filter)
            where_clauses.append(f"f.status IN ({placeholders})")
            params.extend(status_filter)

        sql = f"""
            SELECT
                f.id, f.fingerprint, f.scope_id, f.source, f.user_id, f.fact_type, f.target,
                f.content, f.status, f.salience, f.ref_count, f.last_reinforced_at,
                f.last_recalled_at, f.source_episode_ids, f.source_message_ids,
                f.search_text, f.created_at, f.updated_at,
                s.label AS scope_label
            FROM semantic_facts f
            LEFT JOIN semantic_scopes s ON s.id = f.scope_id
            WHERE {" AND ".join(where_clauses)}
            ORDER BY CASE f.status WHEN 'hot' THEN 0 ELSE 1 END, f.salience DESC, f.updated_at DESC
            LIMIT ? OFFSET ?
        """
        params.extend([limit, offset])
        with self._lock:
            cursor = self._conn.execute(sql, params)
            rows = [dict(row) for row in cursor.fetchall()]
        for row in rows:
            for key in ("source_episode_ids", "source_message_ids"):
                if row.get(key):
                    try:
                        row[key] = json.loads(row[key])
                    except (json.JSONDecodeError, TypeError):
                        pass
        return rows

    def get_hot_semantic_facts(
        self,
        *,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        limit: int = 4,
        max_chars: int = 420,
    ) -> List[Dict[str, Any]]:
        """Return a small set of currently hot semantic facts for prompt injection."""
        rows = self.list_semantic_facts(
            source_filter=source_filter,
            user_id_filter=user_id_filter,
            status_filter=["hot"],
            limit=max(limit * 2, limit),
            offset=0,
        )
        selected: list[Dict[str, Any]] = []
        used = 0
        for row in rows:
            row_cost = len(str(row.get("target") or "")) + len(str(row.get("content") or "")) + 12
            if selected and used + row_cost > max_chars:
                continue
            selected.append(row)
            used += row_cost
            if len(selected) >= limit or used >= max_chars:
                break
        return selected

    def mark_semantic_fact_recalled(self, fact_id: int, *, current_turn: int | None = None) -> bool:
        """Mark a semantic fact as recently used and keep its scope hot."""
        if fact_id is None:
            return False
        now_ts = time.time()
        with self._lock:
            row = self._conn.execute(
                "SELECT scope_id FROM semantic_facts WHERE id = ?",
                (int(fact_id),),
            ).fetchone()
            cursor = self._conn.execute(
                """UPDATE semantic_facts
                   SET status = 'hot',
                       last_recalled_at = ?,
                       updated_at = ?
                   WHERE id = ?""",
                (now_ts, now_ts, int(fact_id)),
            )
            if row and row["scope_id"] is not None:
                self._conn.execute(
                    """UPDATE semantic_scopes
                       SET status = 'active',
                           last_active_turn = MAX(COALESCE(last_active_turn, 0), ?),
                           updated_at = ?
                       WHERE id = ?""",
                    (int(current_turn or 0), now_ts, int(row["scope_id"])),
                )
            self._conn.commit()
        return cursor.rowcount > 0

    def semantic_memory_gauge(
        self,
        *,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        max_hot_chars: int = SEMANTIC_HOT_CHAR_BUDGET,
    ) -> Dict[str, Any]:
        """Return hot/cold semantic memory pressure information."""
        where_clauses = ["1=1"]
        params: list[Any] = []
        if source_filter is not None:
            placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"source IN ({placeholders})")
            params.extend(source_filter)
        if user_id_filter is not None:
            where_clauses.append("user_id = ?")
            params.append(user_id_filter)
        where_sql = " AND ".join(where_clauses)

        with self._lock:
            hot_row = self._conn.execute(
                f"""SELECT
                        COALESCE(SUM(LENGTH(target) + LENGTH(content) + 12), 0) AS used_chars,
                        COUNT(*) AS fact_count
                    FROM semantic_facts
                    WHERE status = 'hot' AND {where_sql}""",
                params,
            ).fetchone()
            cold_row = self._conn.execute(
                f"SELECT COUNT(*) AS fact_count FROM semantic_facts WHERE status != 'hot' AND {where_sql}",
                params,
            ).fetchone()
        used_chars = int((hot_row["used_chars"] if hot_row else 0) or 0)
        pct = (float(used_chars) / float(max_hot_chars)) * 100.0 if max_hot_chars else 0.0
        return {
            "used_chars": used_chars,
            "max_chars": int(max_hot_chars),
            "pct": pct,
            "hot_count": int((hot_row["fact_count"] if hot_row else 0) or 0),
            "cold_count": int((cold_row["fact_count"] if cold_row else 0) or 0),
        }

    def tick_semantic_scopes(
        self,
        *,
        turn: int,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        cool_turns: int = SEMANTIC_SCOPE_COOL_TURNS,
    ) -> List[str]:
        """Auto-cool inactive semantic scopes and their facts."""
        where_clauses = [
            "status = 'active'",
            "(? - COALESCE(last_active_turn, 0)) >= ?",
        ]
        params: list[Any] = [int(turn), int(cool_turns)]
        if source_filter is not None:
            placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"source IN ({placeholders})")
            params.extend(source_filter)
        if user_id_filter is not None:
            where_clauses.append("user_id = ?")
            params.append(user_id_filter)

        with self._lock:
            cursor = self._conn.execute(
                f"SELECT id, label FROM semantic_scopes WHERE {' AND '.join(where_clauses)}",
                params,
            )
            stale_rows = cursor.fetchall()
            if not stale_rows:
                return []
            scope_ids = [int(row["id"]) for row in stale_rows]
            placeholders = ",".join("?" for _ in scope_ids)
            now_ts = time.time()
            self._conn.execute(
                f"UPDATE semantic_scopes SET status = 'cold', updated_at = ? WHERE id IN ({placeholders})",
                [now_ts, *scope_ids],
            )
            self._conn.execute(
                f"UPDATE semantic_facts SET status = 'cold', updated_at = ? WHERE scope_id IN ({placeholders})",
                [now_ts, *scope_ids],
            )
            self._conn.commit()
        return [str(row["label"]) for row in stale_rows if row["label"]]

    def rebalance_semantic_facts(
        self,
        *,
        source_filter: List[str] = None,
        user_id_filter: str = None,
        max_hot_chars: int = SEMANTIC_HOT_CHAR_BUDGET,
        archive_pct: int = SEMANTIC_GAUGE_ARCHIVE_PCT,
        target_pct: int = SEMANTIC_GAUGE_TARGET_PCT,
    ) -> Dict[str, Any]:
        """Demote low-priority hot facts when the semantic memory budget gets tight."""
        gauge = self.semantic_memory_gauge(
            source_filter=source_filter,
            user_id_filter=user_id_filter,
            max_hot_chars=max_hot_chars,
        )
        actions: list[str] = []
        if gauge["pct"] < float(archive_pct):
            if gauge["pct"] >= float(SEMANTIC_GAUGE_WARN_PCT):
                actions.append("warn")
            gauge["actions"] = actions
            return gauge

        where_clauses = ["status = 'hot'"]
        params: list[Any] = []
        if source_filter is not None:
            placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"source IN ({placeholders})")
            params.extend(source_filter)
        if user_id_filter is not None:
            where_clauses.append("user_id = ?")
            params.append(user_id_filter)

        with self._lock:
            cursor = self._conn.execute(
                f"""SELECT id, target, content
                    FROM semantic_facts
                    WHERE {' AND '.join(where_clauses)}
                    ORDER BY salience ASC, ref_count ASC,
                             COALESCE(last_recalled_at, 0) ASC,
                             COALESCE(last_reinforced_at, 0) ASC,
                             updated_at ASC""",
                params,
            )
            candidates = [dict(row) for row in cursor.fetchall()]

            target_chars = int(max_hot_chars * (float(target_pct) / 100.0))
            used_chars = int(gauge["used_chars"])
            cooled = 0
            for row in candidates:
                if used_chars <= target_chars:
                    break
                if (len(candidates) - cooled) <= 1:
                    break
                row_cost = len(str(row.get("target") or "")) + len(str(row.get("content") or "")) + 12
                self._conn.execute(
                    "UPDATE semantic_facts SET status = 'cold', updated_at = ? WHERE id = ?",
                    (time.time(), int(row["id"])),
                )
                used_chars = max(0, used_chars - row_cost)
                cooled += 1
            self._conn.commit()

        refreshed = self.semantic_memory_gauge(
            source_filter=source_filter,
            user_id_filter=user_id_filter,
            max_hot_chars=max_hot_chars,
        )
        if cooled:
            actions.append(f"cooled_{cooled}_facts")
        elif refreshed["pct"] >= float(SEMANTIC_GAUGE_WARN_PCT):
            actions.append("warn")
        refreshed["actions"] = actions
        return refreshed

    # =========================================================================
    # Search
    # =========================================================================

    @staticmethod
    def _sanitize_fts5_query(query: str) -> str:
        """Sanitize user input for safe use in FTS5 MATCH queries.

        FTS5 has its own query syntax where characters like ``"``, ``(``, ``)``,
        ``+``, ``*``, ``{``, ``}`` and bare boolean operators (``AND``, ``OR``,
        ``NOT``) have special meaning.  Passing raw user input directly to
        MATCH can cause ``sqlite3.OperationalError``.

        Strategy:
        - Preserve properly paired quoted phrases (``"exact phrase"``)
        - Strip unmatched FTS5-special characters that would cause errors
        - Wrap unquoted hyphenated terms in quotes so FTS5 matches them
          as exact phrases instead of splitting on the hyphen
        """
        # Step 1: Extract balanced double-quoted phrases and protect them
        # from further processing via numbered placeholders.
        _quoted_parts: list = []

        def _preserve_quoted(m: re.Match) -> str:
            _quoted_parts.append(m.group(0))
            return f"\x00Q{len(_quoted_parts) - 1}\x00"

        sanitized = re.sub(r'"[^"]*"', _preserve_quoted, query)

        # Step 2: Strip remaining (unmatched) FTS5-special characters
        sanitized = re.sub(r'[+{}()\"^]', " ", sanitized)

        # Step 3: Collapse repeated * (e.g. "***") into a single one,
        # and remove leading * (prefix-only needs at least one char before *)
        sanitized = re.sub(r"\*+", "*", sanitized)
        sanitized = re.sub(r"(^|\s)\*", r"\1", sanitized)

        # Step 4: Remove dangling boolean operators at start/end that would
        # cause syntax errors (e.g. "hello AND" or "OR world")
        sanitized = re.sub(r"(?i)^(AND|OR|NOT)\b\s*", "", sanitized.strip())
        sanitized = re.sub(r"(?i)\s+(AND|OR|NOT)\s*$", "", sanitized.strip())

        # Step 5: Wrap unquoted hyphenated terms (e.g. ``chat-send``) in
        # double quotes.  FTS5's tokenizer splits on hyphens, turning
        # ``chat-send`` into ``chat AND send``.  Quoting preserves the
        # intended phrase match.
        sanitized = re.sub(r"\b(\w+(?:-\w+)+)\b", r'"\1"', sanitized)

        # Step 6: Restore preserved quoted phrases
        for i, quoted in enumerate(_quoted_parts):
            sanitized = sanitized.replace(f"\x00Q{i}\x00", quoted)

        return sanitized.strip()

    def search_messages(
        self,
        query: str,
        source_filter: List[str] = None,
        exclude_sources: List[str] = None,
        user_id_filter: str = None,
        role_filter: List[str] = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """
        Full-text search across session messages using FTS5.

        Supports FTS5 query syntax:
          - Simple keywords: "docker deployment"
          - Phrases: '"exact phrase"'
          - Boolean: "docker OR kubernetes", "python NOT java"
          - Prefix: "deploy*"

        Returns matching messages with session metadata, content snippet,
        and surrounding context (1 message before and after the match).
        """
        if not query or not query.strip():
            return []

        query = self._sanitize_fts5_query(query)
        if not query:
            return []

        # Build WHERE clauses dynamically
        where_clauses = ["messages_fts MATCH ?"]
        params: list = [query]

        if source_filter is not None:
            source_placeholders = ",".join("?" for _ in source_filter)
            where_clauses.append(f"s.source IN ({source_placeholders})")
            params.extend(source_filter)

        if exclude_sources is not None:
            exclude_placeholders = ",".join("?" for _ in exclude_sources)
            where_clauses.append(f"s.source NOT IN ({exclude_placeholders})")
            params.extend(exclude_sources)

        if user_id_filter is not None:
            where_clauses.append("s.user_id = ?")
            params.append(user_id_filter)

        if role_filter:
            role_placeholders = ",".join("?" for _ in role_filter)
            where_clauses.append(f"m.role IN ({role_placeholders})")
            params.extend(role_filter)

        where_sql = " AND ".join(where_clauses)
        params.extend([limit, offset])

        sql = f"""
            SELECT
                m.id,
                m.session_id,
                m.role,
                snippet(messages_fts, 0, '>>>', '<<<', '...', 40) AS snippet,
                m.content,
                m.timestamp,
                m.tool_name,
                s.source,
                s.user_id,
                s.model,
                s.started_at AS session_started
            FROM messages_fts
            JOIN messages m ON m.id = messages_fts.rowid
            JOIN sessions s ON s.id = m.session_id
            WHERE {where_sql}
            ORDER BY rank
            LIMIT ? OFFSET ?
        """

        with self._lock:
            try:
                cursor = self._conn.execute(sql, params)
            except sqlite3.OperationalError:
                # FTS5 query syntax error despite sanitization — return empty
                return []
            matches = [dict(row) for row in cursor.fetchall()]

        # Add surrounding context (1 message before + after each match).
        # Done outside the lock so we don't hold it across N sequential queries.
        for match in matches:
            try:
                with self._lock:
                    ctx_cursor = self._conn.execute(
                        """SELECT role, content FROM messages
                           WHERE session_id = ? AND id >= ? - 1 AND id <= ? + 1
                           ORDER BY id""",
                        (match["session_id"], match["id"], match["id"]),
                    )
                    context_msgs = [
                        {"role": r["role"], "content": (r["content"] or "")[:200]}
                        for r in ctx_cursor.fetchall()
                    ]
                match["context"] = context_msgs
            except Exception:
                match["context"] = []

        # Remove full content from result (snippet is enough, saves tokens)
        for match in matches:
            match.pop("content", None)

        return matches

    def search_sessions(
        self,
        source: str = None,
        limit: int = 20,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """List sessions, optionally filtered by source."""
        with self._lock:
            if source:
                cursor = self._conn.execute(
                    "SELECT * FROM sessions WHERE source = ? ORDER BY started_at DESC LIMIT ? OFFSET ?",
                    (source, limit, offset),
                )
            else:
                cursor = self._conn.execute(
                    "SELECT * FROM sessions ORDER BY started_at DESC LIMIT ? OFFSET ?",
                    (limit, offset),
                )
            return [dict(row) for row in cursor.fetchall()]

    # =========================================================================
    # Utility
    # =========================================================================

    def session_count(self, source: str = None) -> int:
        """Count sessions, optionally filtered by source."""
        with self._lock:
            if source:
                cursor = self._conn.execute(
                    "SELECT COUNT(*) FROM sessions WHERE source = ?", (source,)
                )
            else:
                cursor = self._conn.execute("SELECT COUNT(*) FROM sessions")
            return cursor.fetchone()[0]

    def message_count(self, session_id: str = None) -> int:
        """Count messages, optionally for a specific session."""
        with self._lock:
            if session_id:
                cursor = self._conn.execute(
                    "SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)
                )
            else:
                cursor = self._conn.execute("SELECT COUNT(*) FROM messages")
            return cursor.fetchone()[0]

    # =========================================================================
    # Export and cleanup
    # =========================================================================

    def export_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Export a single session with all its messages as a dict."""
        session = self.get_session(session_id)
        if not session:
            return None
        messages = self.get_messages(session_id)
        return {**session, "messages": messages}

    def export_all(self, source: str = None) -> List[Dict[str, Any]]:
        """
        Export all sessions (with messages) as a list of dicts.
        Suitable for writing to a JSONL file for backup/analysis.
        """
        sessions = self.search_sessions(source=source, limit=100000)
        results = []
        for session in sessions:
            messages = self.get_messages(session["id"])
            results.append({**session, "messages": messages})
        return results

    def clear_messages(self, session_id: str) -> None:
        """Delete all messages for a session and reset its counters."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM messages WHERE session_id = ?", (session_id,)
            )
            self._conn.execute(
                "UPDATE sessions SET message_count = 0, tool_call_count = 0 WHERE id = ?",
                (session_id,),
            )
            self._conn.commit()

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and all its messages. Returns True if found."""
        with self._lock:
            cursor = self._conn.execute(
                "SELECT COUNT(*) FROM sessions WHERE id = ?", (session_id,)
            )
            if cursor.fetchone()[0] == 0:
                return False
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            self._conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            self._conn.commit()
            return True

    def prune_sessions(self, older_than_days: int = 90, source: str = None) -> int:
        """
        Delete sessions older than N days. Returns count of deleted sessions.
        Only prunes ended sessions (not active ones).
        """
        import time as _time
        cutoff = _time.time() - (older_than_days * 86400)

        with self._lock:
            if source:
                cursor = self._conn.execute(
                    """SELECT id FROM sessions
                       WHERE started_at < ? AND ended_at IS NOT NULL AND source = ?""",
                    (cutoff, source),
                )
            else:
                cursor = self._conn.execute(
                    "SELECT id FROM sessions WHERE started_at < ? AND ended_at IS NOT NULL",
                    (cutoff,),
                )
            session_ids = [row["id"] for row in cursor.fetchall()]

            for sid in session_ids:
                self._conn.execute("DELETE FROM messages WHERE session_id = ?", (sid,))
                self._conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))

            self._conn.commit()
        return len(session_ids)
