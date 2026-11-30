"""Reuse parsed sources only within one read-only compiler build.

Context-local lifetime avoids stale process-wide models and sharing mutable
authoring state across concurrent requests. Source revision checks remain the
caller's responsibility when files can change during a build.
"""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps

_reads: ContextVar[dict | None] = ContextVar("compiler_build_reads", default=None)


def build_session(function):
    @wraps(function)
    def run(*args, **kwargs):
        if _reads.get() is not None:
            return function(*args, **kwargs)
        token = _reads.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _reads.reset(token)
    return run


def build_read(namespace, key, load):
    """Return a build-owned read model; callers must not mutate it."""
    reads = _reads.get()
    if reads is None:
        return load()
    identity = (namespace, key)
    if identity not in reads:
        reads[identity] = load()
    return reads[identity]
