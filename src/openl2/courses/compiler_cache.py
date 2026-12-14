"""Disposable, deterministic JSON compiler artifacts; never selections or reviews."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unicodedata
from collections import Counter, OrderedDict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import RLock
from typing import Literal

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError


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
        return cls(root, max_entries=48_000, max_bytes=64 * 1024 * 1024)

    def __init__(self, root: Path | None = None, *, max_entries=128, max_bytes=32 * 1024 * 1024, max_entry_bytes=128 * 1024 * 1024, enabled=True):
        self.root = Path(root) if root is not None else None
        self.max_entries, self.max_bytes, self.enabled = max_entries, max_bytes, enabled
        self.max_entry_bytes = max_entry_bytes
        self.memory: OrderedDict[tuple[str, str], str] = OrderedDict()
        self.bytes = 0
        self.lock = RLock()
        self.stats = Counter()

    def _remember(self, namespace, key, encoded):
        if len(encoded.encode()) > self.max_bytes:
            return
        with self.lock:
            old = self.memory.pop((namespace, key), None)
            self.bytes -= len(old.encode()) if old else 0
            self.memory[namespace, key] = encoded
            self.bytes += len(encoded.encode())
            while len(self.memory) > self.max_entries or self.bytes > self.max_bytes:
                _, evicted = self.memory.popitem(last=False)
                self.bytes -= len(evicted.encode())

    def get(self, namespace: str, key: str):
        if not self.enabled:
            return None
        with self.lock:
            encoded = self.memory.get((namespace, key))
            if encoded is not None:
                self.memory.move_to_end((namespace, key))
        source = "memory"
        if encoded is None and self.root is not None:
            try:
                path = self.root / namespace / f"{key}.json"
                if path.stat().st_size <= self.max_entry_bytes:
                    encoded = path.read_text(encoding="utf-8")
                    source = "disk"
            except (OSError, UnicodeError):
                pass
        if encoded is not None:
            try:
                record = CacheRecord.model_validate_json(encoded)
                if record.key == key and fingerprint(record.payload) == record.checksum:
                    self._remember(namespace, key, encoded)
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
        encoded = json.dumps(record.model_dump(mode="json"), sort_keys=True, ensure_ascii=False,
            indent=None if namespace == "viewer" else 2,
            separators=(",", ":") if namespace == "viewer" else None, allow_nan=False) + "\n"
        self._remember(namespace, key, encoded)
        if self.root is None or len(encoded.encode()) > self.max_entry_bytes:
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
