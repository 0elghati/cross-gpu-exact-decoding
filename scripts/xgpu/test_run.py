import hashlib
import json
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path

import matrix
import run
import test_uftrace

W, H = 16, 16
FAKE_NVCR = """#!/usr/bin/env python3
import os, shutil, sys
args = sys.argv[1:]
out = args[args.index("-o") + 1]
if args[0] == "encode":
    open(out, "wb").write(b"fresh")
else:
    shutil.copyfile(os.environ["FAKE_YUV"], out)
sys.exit(int(os.environ.get("FAKE_EXIT", "0")))
"""
FAKE_TRACE_TOOL = """#!/usr/bin/env python3
import os, shutil, sys
bundle, stream, decoded, trace = sys.argv[1:5]
shutil.copyfile(os.environ["FAKE_YUV"], decoded)
shutil.copyfile(os.environ["FAKE_TRACE"], trace)
"""


def executable(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class Runner(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.nvcr = executable(self.tmp / "nvcr", FAKE_NVCR)
        self.trace_tool = executable(self.tmp / "trace", FAKE_TRACE_TOOL)
        self.source = self.tmp / "src.yuv"
        self.source.write_bytes(bytes(range(256)) * (W * H * 3 // 2 * 2 // 256))
        self.seq = matrix.Sequence("tiny", "qcif", self.source, W, H, 2)
        (self.tmp / "trace.bin").write_bytes(test_uftrace.two_units())
        os.environ.update(FAKE_YUV=str(self.source), FAKE_TRACE=str(self.tmp / "trace.bin"))
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ("FAKE_YUV", "FAKE_TRACE", "FAKE_EXIT")])

    def test_encode_argv_fx_and_native(self):
        fx = run.encode_argv(Path("/n"), Path("/b"), self.seq, "dcvc-uf", "nvcr.fx.v1", 21, Path("/o.nvcr"))
        self.assertEqual(fx, ["/n", "encode", "-i", str(self.source), "-o", "/o.nvcr", "-s", "16x16",
                              "--codec", "dcvc-uf", "--engine-dir", "/b", "--frames", "2", "--qp", "21",
                              "--gop-size", "65528", "--numerics", "nvcr.fx.v1"])
        native = run.encode_argv(Path("/n"), Path("/b"), self.seq, "dcvc-rt", "native", 0, Path("/o.nvcr"))
        self.assertEqual(native, fx[:9] + ["dcvc-rt", "--engine-dir", "/b", "--frames", "2", "--qp", "0",
                                           "--gop-size", "65528"])
        self.assertEqual(run.decode_argv(Path("/n"), Path("/b"), "dcvc-rt", Path("/s.nvcr"), Path("/d.yuv")),
                         ["/n", "decode", "-i", "/s.nvcr", "-o", "/d.yuv", "--codec", "dcvc-rt",
                          "--engine-dir", "/b"])

    def test_resume_reencodes_unrecorded_stream(self):
        root = self.tmp / "run"
        cells = [("dcvc-rt", "native", self.seq, 0), ("dcvc-rt", "native", self.seq, 21)]
        stale = root / "streams" / (matrix.stream_id(*cells[0]) + ".nvcr")
        stale.parent.mkdir(parents=True)
        stale.write_bytes(b"stale")  # left by an interrupted run: no record
        recorded = matrix.stream_id(*cells[1])
        (root / "streams.jsonl").write_text(json.dumps({"id": recorded, "encode": {"exit": 0}}) + "\n")
        run.run_encodes(self.nvcr, self.tmp, cells, root, "gpu-a")
        self.assertEqual(stale.read_bytes(), b"fresh")
        records = run.load_jsonl(root / "streams.jsonl")
        self.assertEqual([r["id"] for r in records], [recorded, matrix.stream_id(*cells[0])])
        new = records[1]
        self.assertEqual((new["encode"]["exit"], new["bytes"], new["encoder_gpu"]), (0, 5, "gpu-a"))
        self.assertEqual(new["path"], "streams/dcvc-rt/native/tiny_q00.nvcr")

    def stream_record(self, codec):
        return {"id": f"{codec}/nvcr.fx.v1/tiny_q21", "codec": codec, "numerics": "nvcr.fx.v1",
                "sequence": "tiny", "cls": "qcif", "width": W, "height": H, "frames": 2, "qp": 21,
                "path": "streams/x.nvcr"}

    def test_decode_removes_unkept_yuv(self):
        work = self.tmp / "out"
        record = run.decode_stream(self.nvcr, self.trace_tool, self.tmp, self.stream_record("dcvc-rt"),
                                   self.tmp, self.source, work, False, "gpu-b", "cross", 1)
        self.assertEqual((record["exit"], record["frames_written"], record["leftover_bytes"]), (0, 2, 0))
        self.assertEqual(len(record["plane_hashes"]), 2)
        self.assertIsNone(record["yuv"])
        self.assertIsNone(record["trace"])
        self.assertEqual(list(work.rglob("*.yuv")), [])

    def test_uf_decode_records_trace(self):
        work = self.tmp / "out"
        record = run.decode_stream(self.nvcr, self.trace_tool, self.tmp, self.stream_record("dcvc-uf"),
                                   self.tmp, self.source, work, True, "gpu-b", "reference", 1)
        self.assertEqual(record["trace"]["exit"], 0)
        self.assertTrue(record["trace"]["yuv_matches_cli"])
        self.assertEqual(len(record["trace"]["units"]), 2)
        self.assertTrue((work / record["yuv"]).is_file())

    def test_decode_records_stream_hash_and_encoder(self):
        record = self.stream_record("dcvc-rt")
        record["encoder_gpu"] = "gpu-a"
        (self.tmp / "streams").mkdir()
        (self.tmp / record["path"]).write_bytes(b"the stream")
        out = run.decode_stream(self.nvcr, self.trace_tool, self.tmp, record, self.tmp, self.source,
                                self.tmp / "out", False, "gpu-b", "cross", 1)
        self.assertEqual(out["stream_sha256"], hashlib.sha256(b"the stream").hexdigest())
        self.assertEqual(out["encoder_gpu"], "gpu-a")

    def test_unreadable_trace_recorded(self):
        (self.tmp / "trace.bin").write_bytes(test_uftrace.two_units()[:-20])
        record = run.decode_stream(self.nvcr, self.trace_tool, self.tmp, self.stream_record("dcvc-uf"),
                                   self.tmp, self.source, self.tmp / "out", False, "gpu-b", "cross", 1)
        self.assertIn("truncated", record["trace"]["error"])
        self.assertEqual(record["trace"]["units"], [])

    def test_stale_trace_not_reused(self):
        broken = executable(self.tmp / "broken", "#!/usr/bin/env python3\nimport sys\nsys.exit(-6)\n")
        work = self.tmp / "out"
        stale = work / "traces" / "dcvc-uf/nvcr.fx.v1/tiny_q21.cross.1.trace"
        stale.parent.mkdir(parents=True)
        stale.write_bytes(test_uftrace.two_units())
        record = run.decode_stream(self.nvcr, broken, self.tmp, self.stream_record("dcvc-uf"),
                                   self.tmp, self.source, work, False, "gpu-b", "cross", 1)
        self.assertEqual(record["trace"]["units"], [])
        self.assertNotEqual(record["trace"]["exit"], 0)

    def test_decode_refuses_wrong_source(self):
        record = self.stream_record("dcvc-rt")
        record.update(encode={"exit": 0}, source_sha256="0" * 64)
        with self.assertRaisesRegex(SystemExit, "tiny"):
            run.run_decodes(self.nvcr, self.trace_tool, self.tmp, [record], self.tmp, self.tmp / "out", "gpu-b",
                            "cross", {"tiny": self.source})

    def test_gpu_identity_guards_the_out_dir(self):
        original = run.gpu_identity
        self.addCleanup(setattr, run, "gpu_identity", original)
        run.gpu_identity = lambda: {"nvidia_smi": "GPU A"}
        run.record_gpu(self.tmp / "out", "gpu-a")
        run.record_gpu(self.tmp / "out", "gpu-a")
        self.assertEqual(json.loads((self.tmp / "out" / "gpu.json").read_text())["label"], "gpu-a")
        run.gpu_identity = lambda: {"nvidia_smi": "GPU B"}
        with self.assertRaises(SystemExit):
            run.record_gpu(self.tmp / "out", "gpu-a")

    def test_reference_role_repeats_native(self):
        native = {"id": "a", "numerics": "native"}
        fx = {"id": "b", "numerics": "nvcr.fx.v1"}
        self.assertEqual(run.decode_plan([native, fx], "reference"), [(native, 1), (native, 2), (fx, 1)])
        self.assertEqual(run.decode_plan([native, fx], "cross"), [(native, 1), (fx, 1)])


if __name__ == "__main__":
    unittest.main()
