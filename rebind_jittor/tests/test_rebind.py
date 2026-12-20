"""Small CPU checks for decoding, metric conventions and AGC gradients."""

import unittest

import jittor as jt
import numpy as np

from rebind.evaluation import SegmentationMetrics, decode
from rebind.losses import agc, constant


class ReBindTests(unittest.TestCase):
    def test_nms_and_foreground_threshold(self):
        logits = np.zeros((1, 4, 8), np.float32)
        logits[0, 0, 1] = 9
        logits[0, 1, 2] = 8
        logits[0, 2, 3] = 6
        logits[0, 3, 7] = 9
        masks = np.ones((1, 4, 4, 4), np.float32)
        masks[0, :2, 2:] = -1
        masks[0, 2, :1] = -1
        masks[0, 2, 3:] = -1
        result = decode(
            {"class_queries_logits": jt.array(logits), "masks_queries_logits": jt.array(masks)},
            (4, 4),
        )
        np.testing.assert_array_equal(result[:, 0], [2, 2, 4, 0])

    def test_class_average_includes_false_positives(self):
        m = SegmentationMetrics(2)
        m.update([0, 1], [0, -1])
        m.update([1, -1], [1, -1])
        self.assertEqual(m.compute()["mc_iou"], 0.75)
        self.assertEqual(m.compute()["ch_iou"], 1.0)

    def test_agc_updates_only_the_weaker_branch(self):
        base = jt.zeros((2, 8))
        strong = jt.array([[4.0, 0, 0, 0, 0, 0, 0], [-3.0, 0, 0, 0, 0, 0, 0]]).start_grad()
        weak = jt.array([[-3.0, 0, 0, 0, 0, 0, 0], [4.0, 0, 0, 0, 0, 0, 0]]).start_grad()
        loss = agc(base, strong, weak, constant(np.eye(8)[[0, 0]]))
        g, h = jt.grad(loss, [strong, weak])
        self.assertEqual(abs(g.numpy()[0]).max(), 0)
        self.assertGreater(abs(g.numpy()[1]).max(), 0)
        self.assertGreater(abs(h.numpy()[0]).max(), 0)
        self.assertEqual(abs(h.numpy()[1]).max(), 0)


if __name__ == "__main__":
    unittest.main()
