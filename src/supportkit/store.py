"""Conversation persistence (Strategy). Saves use optimistic concurrency: a save carries the version
it was loaded at, and fails with ConflictError if someone else saved in between."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .errors import ConflictError
from .types import Message, Status, Usage


@dataclass
class ConversationRecord:
    user_id: str
    id: str = field(default_factory=lambda: "conv_" + uuid.uuid4().hex[:12])
    status: Status = Status.ACTIVE
    messages: list[Message] = field(default_factory=list)
    version: int = 0
    idempotency: dict[str, dict[str, Any]] = field(default_factory=dict)  # key → {"text", "message_id"}
    usage: Usage = field(default_factory=Usage)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps({"user_id": self.user_id, "id": self.id, "status": self.status.value,
                           "messages": [m.to_dict() for m in self.messages], "version": self.version,
                           "idempotency": self.idempotency, "usage": vars(self.usage), "metadata": self.metadata,
                           "created_at": self.created_at, "updated_at": self.updated_at})

    @classmethod
    def from_json(cls, raw: str) -> ConversationRecord:
        d = json.loads(raw)
        return cls(user_id=d["user_id"], id=d["id"], status=Status(d["status"]),
                   messages=[Message.from_dict(m) for m in d["messages"]], version=d["version"],
                   idempotency=d["idempotency"], usage=Usage(**d["usage"]), metadata=d["metadata"],
                   created_at=d["created_at"], updated_at=d["updated_at"])


class Store(Protocol):
    def get(self, conversation_id: str) -> ConversationRecord | None: ...

    def save(self, record: ConversationRecord) -> None:
        """Persist and bump `record.version`; raise ConflictError if the stored version moved."""

    def list_for_user(self, user_id: str) -> list[str]: ...


class InMemoryStore:
    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self._lock = threading.Lock()

    def get(self, conversation_id: str) -> ConversationRecord | None:
        raw = self._data.get(conversation_id)
        return ConversationRecord.from_json(raw) if raw else None  # a copy: callers can't mutate the store

    def save(self, record: ConversationRecord) -> None:
        with self._lock:
            current = self._data.get(record.id)
            stored_version = ConversationRecord.from_json(current).version if current else 0
            if stored_version != record.version:
                raise ConflictError(f"{record.id}: stored v{stored_version}, saving from v{record.version}")
            record.version += 1
            record.updated_at = time.time()
            self._data[record.id] = record.to_json()

    def list_for_user(self, user_id: str) -> list[str]:
        return [cid for cid, raw in self._data.items() if json.loads(raw)["user_id"] == user_id]


class SQLiteStore:
    """Durable store. The version check happens in the UPDATE's WHERE clause, so it is atomic
    across processes sharing the file."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        self._local = threading.local()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS conversations(
                id TEXT PRIMARY KEY, user_id TEXT NOT NULL, version INTEGER NOT NULL, body TEXT NOT NULL,
                updated_at REAL NOT NULL)""")
            c.execute("CREATE INDEX IF NOT EXISTS conv_user ON conversations(user_id)")

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            self._local.conn.execute("PRAGMA journal_mode=WAL")
        return self._local.conn

    def get(self, conversation_id: str) -> ConversationRecord | None:
        row = self._conn().execute("SELECT body FROM conversations WHERE id = ?", (conversation_id,)).fetchone()
        return ConversationRecord.from_json(row[0]) if row else None

    def save(self, record: ConversationRecord) -> None:
        c = self._conn()
        new = ConversationRecord.from_json(record.to_json())
        new.version, new.updated_at = record.version + 1, time.time()
        if record.version == 0:
            try:
                c.execute("INSERT INTO conversations VALUES (?, ?, ?, ?, ?)",
                          (new.id, new.user_id, new.version, new.to_json(), new.updated_at))
            except sqlite3.IntegrityError as exc:
                raise ConflictError(f"{record.id} already exists") from exc
        else:
            cur = c.execute("UPDATE conversations SET version = ?, body = ?, updated_at = ? WHERE id = ? AND version = ?",
                            (new.version, new.to_json(), new.updated_at, record.id, record.version))
            if cur.rowcount != 1:
                raise ConflictError(f"{record.id}: version {record.version} is stale")
        record.version, record.updated_at = new.version, new.updated_at

    def list_for_user(self, user_id: str) -> list[str]:
        rows = self._conn().execute("SELECT id FROM conversations WHERE user_id = ? ORDER BY updated_at DESC", (user_id,))
        return [r[0] for r in rows]
