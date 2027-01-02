"""DPO targets must not turn another sample's padding into semantic tokens."""

import unittest

import torch

from GPT_SoVITS.AR.models.utils import make_pad_mask, make_reject_y


class TestRejectSequences(unittest.TestCase):
    def test_short_row_matches_standalone_for_repeat_and_drop(self):
        short = torch.tensor([[10, 11, 12, 13]])
        batch = torch.tensor([[10, 11, 12, 13, 1024, 1024, 1024], [1, 2, 3, 4, 5, 6, 7]])
        changes = set()
        with torch.random.fork_rng(devices=[]):
            for seed in range(32):
                torch.manual_seed(seed)
                alone, expected = make_reject_y(short, torch.tensor([4]))
                torch.manual_seed(seed)
                rejected, lengths = make_reject_y(batch, torch.tensor([4, 7]))
                changes.add(int(expected[0]) - 4)
                self.assertEqual(int(lengths[0]), int(expected[0]))
                torch.testing.assert_close(rejected[0, : lengths[0]], alone[0])
                valid = ~make_pad_mask(lengths)
                self.assertEqual(valid.shape, rejected.shape)
                self.assertFalse((rejected[valid] == 1024).any())
        self.assertLess(min(changes), 0)
        self.assertGreater(max(changes), 0)

    def test_padding_values_do_not_affect_later_rows(self):
        batch = torch.tensor([[0, 7, 8], [4, 3, 2], [9, 0, 0]], dtype=torch.int32)
        lengths = torch.tensor([2, 3, 1])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            first = make_reject_y(batch, lengths)
            torch.manual_seed(7)
            second = make_reject_y(batch.masked_fill(make_pad_mask(lengths), 1024), lengths)
        torch.testing.assert_close(first, second)
        self.assertEqual(first[0].dtype, batch.dtype)
        self.assertEqual(first[1][-1], 1)
