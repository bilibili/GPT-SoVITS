"""Chinese text normalization without speech models."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "GPT_SoVITS"))

from text.zh_normalization import TextNormalizer


class MeasurementTests(unittest.TestCase):
    def setUp(self):
        self.normalizer = TextNormalizer()

    def test_square_millimetres_in_expression(self):
        self.assertEqual(self.normalizer.normalize("K-2×1.5mm²"), ["K减二乘一点五平方毫米"])

    def test_overlapping_units(self):
        for text, expected in (
            ("1mm", "一毫米"),
            ("1mm2~3mm²", "一平方毫米至三平方毫米"),
            ("1mm³~3mm3", "一立方毫米至三立方毫米"),
            ("面积３ｍｍ²", "面积三平方毫米"),
            ("1m/s", "一米每秒"),
            ("1cm²~3m²", "一平方厘米至三平方米"),
            ("1cm3~3m³", "一立方厘米至三立方米"),
            ("1ml", "一毫升"),
            ("1%~3%", "百分之一至百分之三"),
            ("-1°C~3°C", "零下一度至三度"),
        ):
            with self.subTest(text=text):
                self.assertEqual(self.normalizer.normalize(text), [expected])

    def test_letters_inside_words_are_not_units(self):
        self.assertEqual(self.normalizer.normalize("summer"), ["summer"])


if __name__ == "__main__":
    unittest.main()
