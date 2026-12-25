import dataclasses
import tempfile
import unittest
from pathlib import Path

import matrix


class Sequences(unittest.TestCase):
    def by_name(self, name):
        return next(seq for seq in matrix.SEQUENCES if seq.name == name)

    def test_twenty_sequences_and_frames(self):
        self.assertEqual(len(matrix.SEQUENCES), 20)
        for cls in ("qcif", "cif", "720p", "hd"):
            self.assertEqual(sum(seq.cls == cls for seq in matrix.SEQUENCES), 5, cls)
        self.assertEqual(self.by_name("paris").frames, 266)
        self.assertEqual(self.by_name("fourpeople").frames, 600)
        self.assertEqual(self.by_name("johnny").frames, 600)
        self.assertEqual(self.by_name("carphone").frames, 382)
        self.assertEqual(sum(seq.frames for seq in matrix.SEQUENCES), 8198)
        self.assertEqual((self.by_name("basketballdrive").width, self.by_name("basketballdrive").height),
                         (1920, 1080))

    def test_stream_id_format(self):
        akiyo = self.by_name("akiyo")
        self.assertEqual(matrix.stream_id("dcvc-uf", "nvcr.fx.v1", akiyo, 0), "dcvc-uf/nvcr.fx.v1/akiyo_q00")
        self.assertEqual(matrix.stream_id("dcvc-rt", "native", akiyo, 42), "dcvc-rt/native/akiyo_q42")

    def test_constants(self):
        self.assertEqual(matrix.QPS, (0, 21, 42, 63))
        self.assertEqual(matrix.CODECS, ("dcvc-rt", "dcvc-uf"))
        self.assertEqual(matrix.NUMERICS, ("nvcr.fx.v1", "native"))
        self.assertEqual(matrix.GOP_SIZE, 65528)
        self.assertEqual(matrix.PROFILE, {"qcif": "qcif", "cif": "cif", "720p": "720p", "hd": "1080p"})

    def test_short_source_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.yuv"
            path.write_bytes(bytes(16 * 16 * 3 // 2 * 2))
            seq = dataclasses.replace(self.by_name("akiyo"), path=path, width=16, height=16, frames=3)
            with self.assertRaisesRegex(ValueError, "akiyo"):
                matrix.check_source(seq)
            matrix.check_source(dataclasses.replace(seq, frames=2))


if __name__ == "__main__":
    unittest.main()
