"""Private, non-durable SQLite scratch storage for state-layer workflows."""

from __future__ import annotations

import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def transient_sqlite() -> Iterator[sqlite3.Connection]:
    """Yield a file-backed scratch connection and remove it on exit."""

    root = Path(tempfile.mkdtemp(prefix="dataforge-transient-sqlite-"))
    connection: sqlite3.Connection | None = None
    try:
        connection = sqlite3.connect(str(root / "scratch.sqlite"), isolation_level=None)
        connection.execute("BEGIN")
        yield connection
        connection.commit()
    finally:
        if connection is not None:
            connection.close()
        shutil.rmtree(root, ignore_errors=True)
