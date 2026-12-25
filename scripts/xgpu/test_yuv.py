import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

import yuv

W, H = 16, 16


def frames(count: int, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 250, size=(count, W * H * 3 // 2), dtype=np.uint8)


class Yuv(unittest.TestCase):
    def test_frame_size(self):
        self.assertEqual(yuv.frame_size(176, 144), 38016)

    def test_plane_hashes_and_psnr(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, decoded = Path(tmp) / "s.yuv", Path(tmp) / "d.yuv"
            data = frames(2)
            source.write_bytes(data.tobytes())
            decoded.write_bytes(data.tobytes())
            self.assertEqual(yuv.plane_hashes(source, W, H), yuv.plane_hashes(decoded, W, H))
            self.assertEqual(yuv.psnr(decoded, source, W, H), [[math.inf] * 3, [math.inf] * 3])

            changed = data.copy()
            changed[1, : W * H] += 1  # every Y sample of frame 1
            decoded.write_bytes(changed.tobytes())
            a, b = yuv.plane_hashes(source, W, H), yuv.plane_hashes(decoded, W, H)
            self.assertEqual(a[0], b[0])
            self.assertNotEqual(a[1][0], b[1][0])
            self.assertEqual(a[1][1:], b[1][1:])
            scores = yuv.psnr(decoded, source, W, H)
            self.assertAlmostEqual(scores[1][0], 10 * math.log10(255**2 / 1))
            self.assertEqual(scores[1][1:], [math.inf, math.inf])
            self.assertEqual(yuv.max_abs_diff(source, decoded, W, H), [0, 1])

    def test_psnr_uses_same_index_source_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, decoded = Path(tmp) / "s.yuv", Path(tmp) / "d.yuv"
            data = frames(5)
            source.write_bytes(data.tobytes())
            decoded.write_bytes(data[:2].tobytes())  # a decode of the first two frames only
            self.assertEqual(len(yuv.psnr(decoded, source, W, H)), 2)

    def test_partial_trailing_frame_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.yuv"
            path.write_bytes(frames(2).tobytes() + bytes(10))
            self.assertEqual(yuv.count_frames(path, W, H), (2, 10))
            self.assertEqual(len(yuv.plane_hashes(path, W, H)), 2)


if __name__ == "__main__":
    unittest.main()
