"""Unit tests for Turkish & general license plate normalization and multi-line merging."""

from __future__ import annotations

import unittest

from alpr.plates import merge_ocr_boxes, normalize_plate_text, parse_turkish_plate


class TestPlateNormalization(unittest.TestCase):
    def test_standard_turkish_plates(self) -> None:
        self.assertEqual(normalize_plate_text("TR 34 EP 0095"), "34 EP 0095")
        self.assertEqual(normalize_plate_text("34EP0095"), "34 EP 0095")
        self.assertEqual(normalize_plate_text("19 TC 001"), "19 TC 001")
        self.assertEqual(normalize_plate_text("34 A 54811"), "34 A 54811")
        self.assertEqual(normalize_plate_text("33 TC 064"), "33 TC 064")

    def test_turkish_province_parsing(self) -> None:
        parsed = parse_turkish_plate("34 BC 6585")
        self.assertTrue(parsed.is_turkish)
        self.assertEqual(parsed.province_code, "34")
        self.assertEqual(parsed.province_name, "İstanbul")

        parsed_corum = parse_turkish_plate("19 TC 001")
        self.assertTrue(parsed_corum.is_turkish)
        self.assertEqual(parsed_corum.province_name, "Çorum")

    def test_turkish_confusion_disambiguation(self) -> None:
        # O/0 and I/1 disambiguation in Turkish structure
        self.assertEqual(normalize_plate_text("34 EP O095"), "34 EP 0095")
        self.assertEqual(normalize_plate_text("34 1C 001"), "34 IC 001")

    def test_non_turkish_and_vanity_plates(self) -> None:
        self.assertEqual(normalize_plate_text("E796 KOY"), "E796 KOY")
        self.assertEqual(normalize_plate_text("ugH - Idk"), "UGH-IDK")
        self.assertEqual(normalize_plate_text("NOT 2B"), "NOT 2B")
        self.assertFalse(parse_turkish_plate("UGH-IDK").is_turkish)

    def test_multiline_merge_order(self) -> None:
        # Simulates two-line plate like 34 BC / 6585 detected out of order
        ocr_items = [
            ([[10, 60], [180, 60], [180, 110], [10, 110]], "6585", 0.94),
            ([[90, 10], [180, 10], [180, 50], [90, 50]], "BC", 0.92),
            ([[10, 10], [75, 10], [75, 50], [10, 50]], "34", 0.95),
        ]
        merged, conf = merge_ocr_boxes(ocr_items)
        self.assertEqual(merged, "34 BC 6585")
        self.assertGreater(conf, 0.9)


if __name__ == "__main__":
    unittest.main()
