import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("ai_edge_litert"),
                     "requires the optional LiteRT export environment")
class ResNet18PrepackingTests(unittest.TestCase):
    def test_lane_order_and_channel_tails(self):
        import numpy as np
        from scripts.export_litert_model import pack_weights

        weights = (np.arange(2 * 147, dtype=np.int32) - 128).astype(np.int8)
        packed = pack_weights(weights.reshape(2, 7, 7, 3))
        self.assertEqual(packed.shape, (2, 18))
        for channel, row in enumerate(weights.reshape(2, 147)):
            expected = [int.from_bytes(row[k:k + 8].tobytes(), "little")
                        for k in range(0, 144, 8)]
            self.assertEqual(packed[channel].tolist(), expected)
            self.assertEqual(pack_weights(weights.reshape(2, 147))[channel].tolist(), expected)

    def test_short_and_invalid_inputs(self):
        import numpy as np
        from scripts.export_litert_model import pack_weights

        self.assertEqual(pack_weights(np.zeros((2, 7), np.int8)).shape, (2, 0))
        for weights in (np.zeros((2, 1, 1, 8), np.uint8), np.zeros((2, 1, 8), np.int8)):
            with self.assertRaises(ValueError):
                pack_weights(weights)
