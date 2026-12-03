"""SQLite storage for ALPR detection logs and authorized/watchlist plate checks."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional, Union

import pandas as pd


class ALPRDatabase:
    def __init__(self, db_path: Union[str, Path] = "outputs/alpr_logs.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    source TEXT NOT NULL,
                    plate_text TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    vehicle_type TEXT,
                    detector_source TEXT,
                    is_turkish INTEGER NOT NULL,
                    province_name TEXT,
                    status TEXT NOT NULL DEFAULT 'STANDARD'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS watchlist (
                    plate_text TEXT PRIMARY KEY,
                    category TEXT NOT NULL,
                    note TEXT
                )
                """
            )

    def upsert_watchlist(self, plate_text: str, category: str = "AUTHORIZED", note: str = "") -> None:
        norm = plate_text.strip().upper()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO watchlist (plate_text, category, note)
                VALUES (?, ?, ?)
                ON CONFLICT(plate_text) DO UPDATE SET category=excluded.category, note=excluded.note
                """,
                (norm, category.upper(), note),
            )

    def remove_watchlist(self, plate_text: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM watchlist WHERE plate_text = ?", (plate_text.strip().upper(),))

    def get_watchlist(self) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query("SELECT plate_text, category, note FROM watchlist ORDER BY plate_text", conn)

    def check_plate_status(self, plate_text: str) -> str:
        norm = plate_text.strip().upper()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT category FROM watchlist WHERE plate_text = ?", (norm,)
            ).fetchone()
        return row[0] if row else "STANDARD"

    def log_detection(
        self,
        source: str,
        plate_text: str,
        confidence: float,
        vehicle_type: str = "car",
        detector_source: str = "yolo_plate",
        is_turkish: bool = False,
        province_name: Optional[str] = None,
    ) -> str:
        status = self.check_plate_status(plate_text)
        ts = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO detections (
                    timestamp, source, plate_text, confidence, vehicle_type,
                    detector_source, is_turkish, province_name, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    source,
                    plate_text.strip().upper(),
                    float(confidence),
                    vehicle_type,
                    detector_source,
                    int(is_turkish),
                    province_name or "",
                    status,
                ),
            )
        return status

    def recent_logs(self, limit: int = 100) -> pd.DataFrame:
        with self._connect() as conn:
            return pd.read_sql_query(
                """
                SELECT id, timestamp, source, plate_text, ROUND(confidence, 3) AS confidence,
                       vehicle_type, detector_source, province_name, status
                FROM detections
                ORDER BY id DESC
                LIMIT ?
                """,
                conn,
                params=(limit,),
            )

    def clear_logs(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM detections")
