"""Exercise the G2PW input builder without loading the tokenizer or model."""

import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Load dataset.py and its relative utils import without importing the ONNX backend.
_g2pw = Path(__file__).resolve().parent / "GPT_SoVITS" / "text" / "g2pw"
_spec = importlib.util.spec_from_file_location(
    "_g2pw_dataset", _g2pw / "dataset.py", submodule_search_locations=[str(_g2pw)]
)
dataset = importlib.util.module_from_spec(_spec)
with patch.dict(sys.modules, {_spec.name: dataset}):
    _spec.loader.exec_module(dataset)


class Tokenizer:
    def tokenize(self, word):
        return [word]

    def convert_tokens_to_ids(self, tokens):
        return list(range(len(tokens)))


class PhonemeMaskTest(unittest.TestCase):
    def test_query_order_and_mask_modes(self):
        inputs = {
            "tokenizer": Tokenizer(),
            "labels": ["a", "b", "c"],
            "char2phonemes": {"行": [0, 2], "重": [1]},
            "chars": ["行", "重"],
            "texts": ["重行", "重行", "行"],
            "query_ids": [0, 1, 0],
        }
        for enabled, cache, expected in [
            (True, None, [[0, 1, 0], [1, 0, 1], [1, 0, 1]]),
            (True, {"行": [0, 0, 1], "重": [1, 0, 0]}, [[1, 0, 0], [0, 0, 1], [0, 0, 1]]),
            (False, None, [[1, 1, 1]] * 3),
        ]:
            with self.subTest(enabled=enabled, cache=cache):
                batch = dataset.prepare_onnx_input(**inputs, use_mask=enabled, char_phoneme_masks=cache)
                self.assertEqual(batch["phoneme_masks"].dtype, np.float32)
                np.testing.assert_array_equal(batch["phoneme_masks"], expected)
                np.testing.assert_array_equal(batch["char_ids"], [1, 0, 0])
