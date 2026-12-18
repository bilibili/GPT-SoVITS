import unittest

import torch

from GPT_SoVITS.AR.models.utils import logits_to_probs


class SamplingTest(unittest.TestCase):
    def test_nonpositive_top_k_disables_filtering(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        for top_k in (0, -100):
            with self.subTest(top_k=top_k):
                torch.testing.assert_close(logits_to_probs(logits, top_k=top_k), logits.softmax(dim=-1))
        torch.testing.assert_close(logits_to_probs(logits, top_k=1), torch.tensor([[0.0, 0.0, 1.0]]))
