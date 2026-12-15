"""Shared PostgreSQL connection pools for the query path.

Retrievers used to open (and tear down) a connection for every statement. This
module keeps one ``psycopg_pool.ConnectionPool`` per (DSN, read-only) pair for
the life of the process and hands out connections from it.

* ``read_only=True`` pools set ``default_transaction_read_only=on`` on every
  connection, so anything borrowed from them cannot write, whatever SQL runs.
* ``pool.connection()`` commits on success, rolls back on error and returns the
  connection to the pool, so ``SET LOCAL`` settings never leak to the next user.
* ``check_connection`` validates a connection when it is borrowed, so a
  restarted PostgreSQL is recovered from transparently.
"""
from __future__ import annotations

import atexit
import threading
from contextlib import contextmanager
from typing import Any, Iterator

DEFAULT_MAX_SIZE = 5

_lock = threading.Lock()
_pools: dict[tuple[str, bool], Any] = {}


def _get_pool(dsn: str, read_only: bool, connect_timeout: float, max_size: int):
    key = (dsn, read_only)
    pool = _pools.get(key)
    if pool is not None:
        return pool
    with _lock:
        pool = _pools.get(key)
        if pool is None:
            from psycopg_pool import ConnectionPool

            kwargs: dict[str, Any] = {"connect_timeout": int(connect_timeout)}
            if read_only:
                kwargs["options"] = "-c default_transaction_read_only=on"
            pool = ConnectionPool(
                dsn,
                min_size=1,
                max_size=max_size,
                kwargs=kwargs,
                check=ConnectionPool.check_connection,
                open=False,
                name="clinical-ro" if read_only else "clinical-rw",
            )
            pool.open()
            _pools[key] = pool
    return pool


@contextmanager
def connection(
    dsn: str,
    *,
    read_only: bool = False,
    connect_timeout: float = 30.0,
    max_size: int = DEFAULT_MAX_SIZE,
) -> Iterator[Any]:
    """Borrow a pooled connection (commit on success, rollback on error)."""
    pool = _get_pool(dsn, read_only, connect_timeout, max_size)
    with pool.connection(timeout=connect_timeout) as conn:
        yield conn


def close_all() -> None:
    """Close every pool (process shutdown, tests)."""
    with _lock:
        pools = list(_pools.values())
        _pools.clear()
    for pool in pools:
        try:
            pool.close()
        except Exception:  # noqa: BLE001 - best effort at shutdown
            pass


atexit.register(close_all)
