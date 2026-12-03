"""Unit tests for SQLite ALPR logging and watchlist management."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from alpr.storage import ALPRDatabase


class TestALPRStorage(unittest.TestCase):
    def test_watchlist_and_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = ALPRDatabase(Path(tmpdir) / "test.db")
            db.upsert_watchlist("34 EP 0095", "AUTHORIZED", "Company vehicle")
            db.upsert_watchlist("19 TC 001", "BLACKLIST", "Restricted")

            s1 = db.log_detection("audi plaka.jpg", "34 EP 0095", 0.94, "car", "yolo_plate", True, "İstanbul")
            s2 = db.log_detection("siyah-plaka.jpg", "19 TC 001", 0.89, "car", "yolo_plate", True, "Çorum")
            s3 = db.log_detection("car.jpg", "E796 KOY", 0.91, "car", "yolo_plate", False, None)

            self.assertEqual(s1, "AUTHORIZED")
            self.assertEqual(s2, "BLACKLIST")
            self.assertEqual(s3, "STANDARD")

            logs = db.recent_logs(10)
            self.assertEqual(len(logs), 3)
            self.assertEqual(logs.iloc[0]["plate_text"], "E796 KOY")

            wl = db.get_watchlist()
            self.assertEqual(len(wl), 2)


if __name__ == "__main__":
    unittest.main()
