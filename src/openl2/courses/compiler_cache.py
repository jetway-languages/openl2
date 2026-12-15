"""Disposable, deterministic JSON compiler artifacts; never selections or reviews."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unicodedata
import zlib
from collections import Counter, OrderedDict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Literal
from weakref import finalize

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from .build_session import after_build, build_index

_AUTHORING_DISK_BYTES = 512 * 1024 * 1024


def fingerprint(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def compiler_revision() -> str:
    """Code changes, including adapters and validation rules, invalidate artifacts."""
    # Include shared tokenization and language adapters outside courses/.
    root = Path(__file__).parent.parent
    digest = sha256(f"compiler-cache-v1:{sys.version_info[:2]}:{unicodedata.unidata_version}".encode())
    for path in sorted(root.rglob("*")):
        if path.suffix not in {".py", ".yaml", ".yml"} or "__pycache__" in path.parts:
            continue
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class CacheRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1] = 1
    key: str
    checksum: str
    payload: JsonValue


class _AuthoringStore:
    """One local index for the many small proofs generated in an edit cycle."""

    def __init__(self, root: Path):
        self.root = root
        self.connection: sqlite3.Connection | None = None
        self.pending: list[tuple[str, str, str | bytes]] = []
        self.pending_size = 0

    def _connect(self) -> sqlite3.Connection | None:
        # A busy database can take the full timeout for every lookup.
        # Keep a failed open local to this build and retry in the next one.
        if self.connection is None:
            self.connection = build_index("authoring_connection", self, self._open)
        return self.connection

    def _open(self) -> sqlite3.Connection | None:
        db = None
        try:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            db = sqlite3.connect(self.root / "openl2-compiler.sqlite3", timeout=0.05, check_same_thread=False)
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA synchronous=NORMAL")
            page_size, = db.execute("PRAGMA page_size").fetchone()
            db.execute(f"PRAGMA max_page_count={_AUTHORING_DISK_BYTES // page_size}")
            # Keep the key index separate from large payloads. This also
            # lets SQLite append new records instead of splitting index pages.
            db.execute(
                "CREATE TABLE IF NOT EXISTS proofs (namespace TEXT, key TEXT, value BLOB, "
                "PRIMARY KEY(namespace, key))"
            )
        except (OSError, sqlite3.Error):
            if db is not None:
                db.close()
            return None
        finalize(self, db.close)
        return db

    def get(self, namespace: str, key: str, limit: int) -> str | None:
        db = self._connect()
        if db is None:
            return None
        row = db.execute(
            "SELECT value FROM proofs WHERE namespace=? AND key=? AND length(CAST(value AS BLOB)) <= ?",
            (namespace, key, limit),
        ).fetchone()
        if not row:
            return None
        value = row[0]
        if isinstance(value, bytes):
            decoder = zlib.decompressobj()
            data = decoder.decompress(value, limit + 1)
            if len(data) > limit or not decoder.eof or decoder.unused_data:
                return None
            return data.decode()
        return value if isinstance(value, str) else None

    def enqueue(self, namespace: str, key: str, encoded: str, raw: bytes) -> bool | None:
        """Return whether the batch is full, or None if disk storage is unavailable."""
        if self._connect() is None:
            return None
        self.pending.append((namespace, key, zlib.compress(raw, 1) if len(raw) >= 1024 else encoded))
        self.pending_size += len(raw)
        return len(self.pending) >= 256 or self.pending_size >= 1024 * 1024

    def flush(self) -> list[tuple[str, str, str | bytes]]:
        if not self.pending:
            return []
        rows = self.pending
        self.pending = []
        self.pending_size = 0
        # A concurrent preview can read throughout compilation. Take the
        # write lock only while adding one group of already encoded records.
        db = self.connection
        assert db is not None  # Only connected stores accept pending rows.
        insert = "INSERT OR REPLACE INTO proofs VALUES (?, ?, ?)"
        try:
            with db:
                db.executemany(insert, rows)
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_FULL:
                raise
            # Reclaim one group of records and retry once. A table scan takes
            # the oldest inserts first on a new database and also works with
            # earlier WITHOUT ROWID caches. Keep hits read-only.
            with db:
                db.execute("DELETE FROM proofs WHERE (namespace, key) IN "
                           "(SELECT namespace, key FROM proofs NOT INDEXED LIMIT 2048)")
            with db:
                db.executemany(insert, rows)
        return rows


class CompilerCache:
    """Bounded process reuse, optionally persisted with atomic, content-keyed writes.

    A cache miss/corrupt file/unwritable directory always falls back to compilation.
    JSON has no timestamps or machine-specific Python serialization. Reading a
    record returns a new object, so rejected/stale annotations cannot poison it.
    """

    @classmethod
    def for_authoring(cls) -> CompilerCache:
        """Reuse results between requests. Disk storage is an explicit opt-in."""
        directory = os.environ.get("OPENL2_COMPILER_CACHE_DIR", "").strip()
        root = Path(directory).expanduser().absolute() if directory else None
        cache = cls(root, max_entries=48_000, max_bytes=64 * 1024 * 1024)
        if root is not None:
            cache._store = _AuthoringStore(root)
        return cache

    def __init__(self, root: Path | None = None, *, max_entries=128, max_bytes=32 * 1024 * 1024, max_entry_bytes=128 * 1024 * 1024, enabled=True):
        self.root = Path(root) if root is not None else None
        self.max_entries, self.max_bytes, self.enabled = max_entries, max_bytes, enabled
        self.max_entry_bytes = max_entry_bytes
        self._memory: OrderedDict[tuple[str, str], bytes] = OrderedDict()
        self.bytes = 0
        self.lock = RLock()
        self.stats = Counter()
        self._store: _AuthoringStore | None = None

    def _remember(self, namespace: str, key: str, raw: bytes) -> None:
        if len(raw) > self.max_bytes:
            return
        with self.lock:
            old = self._memory.pop((namespace, key), b"")
            self._memory[namespace, key] = raw
            self.bytes += len(raw) - len(old)
            while len(self._memory) > self.max_entries or self.bytes > self.max_bytes:
                _, evicted = self._memory.popitem(last=False)
                self.bytes -= len(evicted)

    def _flush(self) -> None:
        with self.lock:
            if self._store is None:
                return
            try:
                for namespace, _, _ in self._store.flush():
                    self.stats[f"{namespace}_writes"] += 1
            except (OSError, sqlite3.Error):
                self.stats["disk_errors"] += 1

    def get(self, namespace: str, key: str):
        if not self.enabled:
            return None
        with self.lock:
            encoded: str | bytes | None = self._memory.get((namespace, key))
            if encoded is not None:
                self._memory.move_to_end((namespace, key))
        source = "memory"
        if encoded is None and self.root is not None:
            try:
                if self._store is not None:
                    with self.lock:
                        encoded = self._store.get(namespace, key, self.max_entry_bytes)
                else:
                    path = self.root / namespace / f"{key}.json"
                    if path.stat().st_size <= self.max_entry_bytes:
                        encoded = path.read_text(encoding="utf-8")
                source = "disk"
            except (OSError, UnicodeError, sqlite3.Error, zlib.error):
                pass
        if encoded is not None:
            try:
                record = CacheRecord.model_validate_json(encoded)
                # Only immutable bytes from put() or a verified disk record
                # enter memory. Re-parse them to isolate each caller's result.
                if record.key == key and (source == "memory" or fingerprint(record.payload) == record.checksum):
                    if isinstance(encoded, str):
                        self._remember(namespace, key, encoded.encode())
                    with self.lock:
                        self.stats[f"{namespace}_{source}_hits"] += 1
                    return record.payload
            except (ValidationError, ValueError, TypeError):
                pass
        with self.lock:
            self.stats[f"{namespace}_misses"] += 1
        return None

    def put(self, namespace: str, key: str, payload):
        if not self.enabled:
            return
        record = CacheRecord(key=key, checksum=fingerprint(payload), payload=payload)
        # A viewer snapshot repeats many nested records. Pretty-printing can
        # push a valid snapshot above the disk-entry limit and silently force
        # every warm start to rebuild. Keep this disposable artifact compact;
        # annotation/validation entries and authored analysis sidecars stay readable.
        if self._store is not None or self.root is None:
            encoded = record.model_dump_json()
        else:
            encoded = json.dumps(record.model_dump(mode="json"), sort_keys=True, ensure_ascii=False,
                indent=None if namespace == "viewer" else 2,
                separators=(",", ":") if namespace == "viewer" else None, allow_nan=False) + "\n"
        raw = encoded.encode()
        self._remember(namespace, key, raw)
        if self.root is None or len(raw) > self.max_entry_bytes:
            return
        if self._store is not None:
            with self.lock:
                full = self._store.enqueue(namespace, key, encoded, raw)
                if full is None:
                    self.stats["disk_errors"] += 1
                    return
            if full:
                self._flush()
            else:
                after_build(self._flush)
            return
        temporary = None
        try:
            directory = self.root / namespace
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as output:
                temporary = Path(output.name)
                output.write(encoded)
            os.replace(temporary, directory / f"{key}.json")
            with self.lock:
                self.stats[f"{namespace}_writes"] += 1
        except OSError:
            pass
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass
