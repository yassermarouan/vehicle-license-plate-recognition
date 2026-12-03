"""API route tests for the Starlette ALPR web app."""

from __future__ import annotations

import unittest

from starlette.testclient import TestClient

from app import app


class TestWebApp(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    def test_index_and_samples(self) -> None:
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Araç Plaka Tanıma Sistemi", res.text)

        samples = self.client.get("/api/samples")
        self.assertEqual(samples.status_code, 200)
        payload = samples.json()
        self.assertIn("audi plaka.jpg", payload["images"])

    def test_detect_sample_image_endpoint(self) -> None:
        res = self.client.post(
            "/api/detect/image",
            data={"sample_name": "siyah-plaka.jpg", "auto_log": "false"},
        )
        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertGreaterEqual(len(body["plates"]), 1)
        self.assertEqual(body["plates"][0]["text"], "19 TC 001")
        self.assertEqual(body["plates"][0]["province"], "Çorum")


if __name__ == "__main__":
    unittest.main()
