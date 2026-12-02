"""Where cooldowns and quota counters live.

Account-level facts (a provider is rate limited, 37 of 50 daily requests are used) must be shared by
every process using the same key, so they go through a :class:`StateStore`. Values are small JSON
dicts and timestamps are epoch seconds, because monotonic clocks differ between processes.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Callable, Iterator, MutableMapping
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, Protocol

_dump_value = json.JSONEncoder(separators=(",", ":")).encode
_decode_text = json.JSONDecoder().decode


class StateStore(Protocol):
    """Atomic read-modify-write access to a small key/value map.

    A store shared by processes may also offer ``version() -> int``, a number that changes whenever
    another process commits (see :meth:`SQLiteStore.version`). Requests waiting for quota poll it to
    wake up when another process frees some; without it they sleep until their computed delay.
    """

    def transaction(self) -> AbstractContextManager[MutableMapping[str, Any]]:
        """Exclusive view of the state; changes are committed when the block exits normally.

        Always assign modified values back (``tx[key] = value``) instead of mutating them in place.
        """
        ...

    def close(self) -> None: ...


class MemoryStore:
    """Process-local state (the default)."""

    def __init__(self) -> None:
        self._data: dict[str, Any] = {}
        self._lock = threading.RLock()

    @contextmanager
    def transaction(self) -> Iterator[MutableMapping[str, Any]]:
        with self._lock:
            # Yield a view so callers can duck-type ``keys_with_prefix`` / ``items_with_prefix``
            # the same way they do with :class:`_SQLiteView` (a bare dict has neither).
            yield _MemoryView(self._data)

    def close(self) -> None:
        pass


class _MemoryView(MutableMapping[str, Any]):
    """MutableMapping over an in-memory dict, with the same prefix helpers as SQLite."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self._data.get(key, default)
        except KeyError:  # preserve Mapping.get semantics for custom key hashes or comparisons
            return default

    def __setitem__(self, key: str, value: Any) -> None:
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def keys_with_prefix(self, prefix: str) -> Iterator[str]:
        return iter(sorted(key for key in self._data if key.startswith(prefix)))

    def items_with_prefix(self, prefix: str) -> Iterator[tuple[str, Any]]:
        return iter((key, self._data[key]) for key in self.keys_with_prefix(prefix))


class SQLiteStore:
    """State shared by processes on one host through a SQLite database in WAL mode.

    WAL needs a local filesystem (not NFS/SMB). Each thread gets its own connection; writers are
    serialized with ``BEGIN IMMEDIATE``. Operations are tiny, so blocking briefly inside asyncio
    code is acceptable.
    """

    def __init__(self, path: str | Path, *, timeout: float = 5.0) -> None:
        self.path = str(path)
        self._timeout = timeout
        self._closed = False
        self._local = threading.local()
        self._connections: list[sqlite3.Connection] = []
        self._guard = threading.Lock()
        conn = self._conn()
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE IF NOT EXISTS freeai_state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
        except BaseException:
            SQLiteStore.close(self)  # subclass initialization may not have finished
            raise

    def _conn(self) -> sqlite3.Connection:
        if self._closed:
            raise RuntimeError(f"SQLiteStore is closed: {self.path}")
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is None:
            # Only this thread uses the connection; close() may run on another one.
            conn = sqlite3.connect(self.path, timeout=self._timeout, isolation_level=None, check_same_thread=False)
            try:
                conn.execute("PRAGMA synchronous=NORMAL")
            except BaseException:
                conn.close()  # not registered with the store yet
                raise
            self._local.conn = conn
            with self._guard:
                if self._closed:
                    conn.close()
                    raise RuntimeError(f"SQLiteStore is closed: {self.path}")
                self._connections.append(conn)
        return conn

    @contextmanager
    def transaction(self) -> Iterator[MutableMapping[str, Any]]:
        conn = self._conn()
        conn.execute("BEGIN IMMEDIATE")
        try:
            view = _SQLiteView(conn)
            yield view
            view.flush()
            conn.execute("COMMIT")
        except BaseException:
            if self._closed and not self._connections:
                raise  # close() already rolled back and closed all registered connections.
            if conn.in_transaction:  # SQLite may already have rolled back, e.g. on SQLITE_FULL.
                conn.execute("ROLLBACK")
            raise

    def version(self) -> int:
        """A number that changes whenever another connection commits: another process, or another
        thread of this one (each thread has its own connection). Clients waiting for quota poll it
        to notice what other processes freed (SQLite's ``PRAGMA data_version``)."""
        row = self._conn().execute("PRAGMA data_version").fetchone()
        return int(row[0])

    def close(self) -> None:
        with self._guard:
            self._closed = True
            for conn in self._connections:
                conn.close()
            self._connections.clear()
        self._local = threading.local()


class _SQLiteView(MutableMapping[str, Any]):
    """Lazy, write-back view of the table inside one transaction."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn
        self._cache: dict[str, Any] = {}
        self._missing: set[str] = set()
        self._dirty: set[str] = set()
        self._deleted: set[str] = set()

    def __getitem__(self, key: str) -> Any:
        if key in self._cache:
            return self._cache[key]
        if key in self._missing or key in self._deleted:
            raise KeyError(key)
        row = self._conn.execute("SELECT value FROM freeai_state WHERE key = ?", (key,)).fetchone()
        if row is None:
            self._missing.add(key)
            raise KeyError(key)
        try:
            raw = row[0]
            # Keep loads()'s BOM diagnostic as the context of a missing-key error.
            value = _decode_text(raw) if type(raw) is str and not raw.startswith("\ufeff") else json.loads(raw)
        except json.JSONDecodeError:
            # Corrupt rows must not crash routing; drop them like a missing key.
            self._cache.pop(key, None)
            self._dirty.discard(key)
            self._deleted.add(key)
            self._missing.add(key)
            raise KeyError(key) from None
        self._cache[key] = value
        return value

    def __setitem__(self, key: str, value: Any) -> None:
        self._cache[key] = value
        self._dirty.add(key)
        self._missing.discard(key)
        self._deleted.discard(key)

    def __delitem__(self, key: str) -> None:
        self[key]  # raise KeyError when absent
        self._cache.pop(key, None)
        self._dirty.discard(key)
        self._deleted.add(key)

    def __iter__(self) -> Iterator[str]:
        if self._dirty or self._deleted:
            return iter(sorted(self._overlay_keys()))
        rows = self._conn.execute("SELECT key FROM freeai_state")
        return iter(sorted(key for (key,) in rows))

    def __len__(self) -> int:
        if not self._dirty and not self._deleted:
            row = self._conn.execute("SELECT COUNT(*) FROM freeai_state").fetchone()
            return int(row[0])
        return len(self._overlay_keys())

    def _overlay_keys(self) -> set[str]:
        keys = {key for (key,) in self._conn.execute("SELECT key FROM freeai_state")}
        keys.update(self._dirty)
        keys.difference_update(self._deleted)
        return keys

    def keys_with_prefix(self, prefix: str) -> Iterator[str]:
        """Keys that start with ``prefix``, including unflushed cache overlays."""
        stored, add = self._prefix_collector()
        # The primary key's binary ordering puts all literal prefix matches together.
        for (key,) in self._conn.execute("SELECT key FROM freeai_state WHERE key >= ? ORDER BY key", (prefix,)):
            if not key.startswith(prefix):
                break
            add(key)
        return iter(self._prefix_overlay(prefix, stored))

    def items_with_prefix(self, prefix: str) -> Iterator[tuple[str, Any]]:
        """``(key, value)`` pairs for ``prefix``, one SQL scan plus cache overlays.

        Order matches :meth:`keys_with_prefix`. Values already in the write-back cache win over
        the row just read from SQLite.
        """
        stored, add = self._prefix_collector()
        if type(prefix) is str and (str, sqlite3.PrepareProtocol) not in sqlite3.adapters:
            # SQLite must not load a potentially large value just to let Python stop at its key.
            rows = self._conn.execute(
                "SELECT key, CASE WHEN instr(key, :prefix) = 1 THEN value END "
                "FROM freeai_state WHERE key >= :prefix ORDER BY key",
                {"prefix": prefix},
            )
        else:
            # An adapter can use a different SQL lower bound from the literal Python prefix.
            rows = self._conn.execute("SELECT key, value FROM freeai_state WHERE key >= ? ORDER BY key", (prefix,))
        for key, raw in rows:
            if not key.startswith(prefix):
                break
            if key in self._deleted:
                continue
            add(key)
            if key not in self._cache:
                try:
                    self._cache[key] = _decode_text(raw) if type(raw) is str else json.loads(raw)
                except json.JSONDecodeError:
                    self._deleted.add(key)
                    continue
        keys = self._prefix_overlay(prefix, stored)
        return iter((key, self._cache[key]) for key in keys)

    def _prefix_collector(self) -> tuple[list[str] | set[str], Callable[[str], None]]:
        if self._dirty or self._deleted:
            keys: set[str] = set()
            return keys, keys.add
        # The primary key already makes the rows of a clean scan unique.
        ordered: list[str] = []
        return ordered, ordered.append

    def _prefix_overlay(self, prefix: str, stored: list[str] | set[str]) -> list[str]:
        """Sorted keys under ``prefix`` with the same overlay contract as ``__iter__``."""
        if isinstance(stored, list):
            if not self._dirty and not self._deleted:
                stored.sort()
                return stored
            stored = set(stored)  # the scan itself may have marked corrupt rows for deletion
        # Read-only cache entries already came from the table.
        stored.update(key for key in self._dirty if key.startswith(prefix))
        stored.difference_update(self._deleted)
        return sorted(stored)

    def flush(self) -> None:
        if self._deleted:
            self._conn.executemany("DELETE FROM freeai_state WHERE key = ?", ((key,) for key in self._deleted))
        if self._dirty:
            self._conn.executemany(
                "INSERT INTO freeai_state (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                ((key, _dump_value(self._cache[key])) for key in self._dirty),
            )
