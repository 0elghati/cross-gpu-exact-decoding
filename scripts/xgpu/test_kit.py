import tempfile
import unittest
from pathlib import Path

import kit


class Normalize(unittest.TestCase):
    def test_paths_become_file_names(self):
        argv = ["--onnx=/tmp/x/p_encode.onnx", "--saveEngine=/tmp/scratch/bundle/p_encode.plan",
                "--minShapes=luma:1x8x64x64", "--builderOptimizationLevel=5", "--stronglyTyped"]
        self.assertEqual(kit.normalize(argv), ["--onnx=p_encode.onnx", "--saveEngine=p_encode.plan",
                                               "--minShapes=luma:1x8x64x64", "--builderOptimizationLevel=5",
                                               "--stronglyTyped"])

    def test_a_call_without_onnx_is_refused(self):
        with self.assertRaises(ValueError):
            kit.normalize(["--saveEngine=/b/p_encode.plan"])


class Sources(unittest.TestCase):
    def test_sources_keep_their_layout_under_the_datasets_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, out = Path(tmp) / "datasets", Path(tmp) / "out"
            source = root / "qcif" / "akiyo_qcif.yuv"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"\x10" * 38016)
            kit.link_sources([source], root, out)
            self.assertEqual((out / "qcif" / "akiyo_qcif.yuv").read_bytes(), source.read_bytes())


if __name__ == "__main__":
    unittest.main()
