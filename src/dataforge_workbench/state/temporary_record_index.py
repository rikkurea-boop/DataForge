"""In-memory indexes for M11 joins; content bytes stay in a temporary spool."""

from __future__ import annotations

import sqlite3
from typing import Self


class TemporaryRecordIndex:
    """Keep record identity and byte offsets, never record payloads, in SQLite."""

    def __init__(self) -> None:
        self._connection = sqlite3.connect(":memory:")
        self._connection.execute(
            "CREATE TABLE record_offsets ("
            "side TEXT NOT NULL, record_id TEXT NOT NULL, asset_id TEXT NOT NULL, "
            "ordinal INTEGER NOT NULL, spool_offset INTEGER NOT NULL, "
            "spool_length INTEGER NOT NULL, "
            "PRIMARY KEY(side, record_id))"
        )

    def add(
        self,
        side: str,
        record_id: str,
        asset_id: str,
        ordinal: int,
        spool_offset: int,
        spool_length: int,
    ) -> bool:
        try:
            self._connection.execute(
                "INSERT INTO record_offsets VALUES (?, ?, ?, ?, ?, ?)",
                (side, record_id, asset_id, ordinal, spool_offset, spool_length),
            )
        except sqlite3.IntegrityError:
            return False
        return True

    def location(self, side: str, record_id: str) -> tuple[str, int, int, int] | None:
        row = self._connection.execute(
            "SELECT asset_id, ordinal, spool_offset, spool_length FROM record_offsets "
            "WHERE side = ? AND record_id = ?",
            (side, record_id),
        ).fetchone()
        if row is None:
            return None
        return str(row[0]), int(row[1]), int(row[2]), int(row[3])

    def close(self) -> None:
        self._connection.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
