"""Filesystem-backed key-value cache for validator and semantic-review model calls."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, TypeVar

from pydantic import BaseModel


DEFAULT_CACHE_ROOT = Path(__file__).resolve().parents[3] / ".cache"
ModelT = TypeVar("ModelT", bound=BaseModel)


class JsonModelCache:
    def __init__(
        self,
        *,
        namespace: str,
        cache_root: Path | None = None,
    ) -> None:
        root = Path(cache_root) if cache_root is not None else DEFAULT_CACHE_ROOT
        self.dir = root / namespace
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, key: object) -> Path:
        key_text = json.dumps(key, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(key_text.encode("utf-8")).hexdigest()
        return self.dir / f"{digest}.json"

    def get(self, key: object, model_class: type[ModelT]) -> ModelT | None:
        path = self._path(key)
        if not path.is_file():
            return None
        try:
            return model_class.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put(self, key: object, value: BaseModel) -> None:
        path = self._path(key)
        path.write_text(value.model_dump_json(), encoding="utf-8")

    def get_or_compute(
        self,
        key: object,
        model_class: type[ModelT],
        compute_fn: Callable[[], ModelT],
    ) -> ModelT:
        cached = self.get(key, model_class)
        if cached is not None:
            return cached
        value = compute_fn()
        self.put(key, value)
        return value
