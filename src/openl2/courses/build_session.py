"""Reuse parsed sources only within one read-only compiler build.

Context-local lifetime avoids stale process-wide models and sharing mutable
authoring state across concurrent requests. Source revision checks remain the
caller's responsibility when files can change during a build.
"""

from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from functools import wraps

_reads: ContextVar[dict | None] = ContextVar("compiler_build_reads", default=None)
_FINISH = object()


def build_session(function):
    @wraps(function)
    def run(*args, **kwargs):
        if _reads.get() is not None:
            return function(*args, **kwargs)
        callbacks: set[Callable[[], None]] = set()
        token = _reads.set({_FINISH: callbacks})
        try:
            return function(*args, **kwargs)
        finally:
            _reads.reset(token)
            for callback in callbacks:
                callback()
    return run


def after_build(callback: Callable[[], None]) -> None:
    """Run once after the outer read, or immediately outside a build."""
    reads = _reads.get()
    if reads is None:
        callback()
    else:
        reads[_FINISH].add(callback)


def build_read(namespace, key, load):
    """Return a build-owned read model; callers must not mutate it."""
    reads = _reads.get()
    if reads is None:
        return load()
    identity = (namespace, key)
    if identity not in reads:
        reads[identity] = load()
    return reads[identity]


def build_index(namespace, owner, load):
    """Share an index only for this exact read model in the current build."""
    # Retain the owner so its id cannot be reused during the build.
    return build_read(namespace, id(owner), lambda: (owner, load()))[1]
