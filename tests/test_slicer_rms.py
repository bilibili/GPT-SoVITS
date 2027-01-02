import unittest

import numpy as np

from tools.slicer2 import get_rms


class SlicerRMSTest(unittest.TestCase):
    def test_overlapping_frames(self):
        samples = np.random.default_rng(42).normal(size=1031)
        for dtype in (np.float32, np.float64):
            audio = samples.astype(dtype)[::2]
            original = audio.copy()
            for width, hop in ((64, 16), (63, 7), (64, 32)):
                with self.subTest(dtype=dtype, width=width, hop=hop):
                    padded = np.pad(audio, width // 2, mode="reflect")
                    expected = [
                        np.sqrt(np.mean(padded[i : i + width] ** 2)) for i in range(0, len(padded) - width + 1, hop)
                    ]
                    actual = get_rms(audio, frame_length=width, hop_length=hop, pad_mode="reflect")
                    np.testing.assert_array_equal(actual, [expected])
                    np.testing.assert_array_equal(audio, original)
