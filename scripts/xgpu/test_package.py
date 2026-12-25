import json
import shutil
import tempfile
import unittest
from pathlib import Path

import package


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


class Package(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        run = self.tmp / "run"
        write(run / "streams" / "dcvc-rt" / "nvcr.fx.v1" / "akiyo_q21.nvcr", b"stream bytes")
        (run / "streams.jsonl").write_text(json.dumps({"id": "dcvc-rt/nvcr.fx.v1/akiyo_q21"}) + "\n")
        write(run / "decodes" / "dcvc-rt" / "nvcr.fx.v1" / "akiyo_q21.reference.1.yuv", b"\x01" * 64)
        write(run / "traces" / "big.trace", b"stays home")
        (run / "decodes.jsonl").write_text(json.dumps(
            {"stream": "dcvc-rt/nvcr.fx.v1/akiyo_q21", "yuv": "decodes/dcvc-rt/nvcr.fx.v1/akiyo_q21.reference.1.yuv"})
            + "\n")
        bundle = self.tmp / "bundle"
        write(bundle / "normative" / "p.fxprog.json", b"{}")
        bundles_json = self.tmp / "bundles.json"
        bundles_json.write_text(json.dumps([{"codec": "dcvc-rt", "profile": "qcif", "bundle_dir": str(bundle)}]))
        self.out = self.tmp / "from-gpu"
        package.build_package(run, bundles_json, self.out, {"gpu": "test"})

    def test_package_round_trip(self):
        self.assertEqual(package.verify_package(self.out), [])
        self.assertTrue((self.out / "streams" / "dcvc-rt" / "nvcr.fx.v1" / "akiyo_q21.nvcr").is_file())
        self.assertTrue((self.out / "programs" / "dcvc-rt" / "p.fxprog.json").is_file())
        self.assertTrue((self.out / "scripts" / "xgpu" / "run.py").is_file())
        self.assertTrue((self.out / "patches" / "nvcr-dcvcuf-entropy-trace-fx.patch").is_file())
        self.assertTrue((self.out / "README.md").is_file())
        self.assertEqual(json.loads((self.out / "run-metadata.json").read_text())["gpu"], "test")
        self.assertFalse((self.out / "traces").exists())

    def test_verify_catches_one_byte(self):
        stream = self.out / "streams" / "dcvc-rt" / "nvcr.fx.v1" / "akiyo_q21.nvcr"
        data = bytearray(stream.read_bytes())
        data[3] ^= 1
        stream.write_bytes(bytes(data))
        self.assertEqual(package.verify_package(self.out), ["streams/dcvc-rt/nvcr.fx.v1/akiyo_q21.nvcr"])

    def test_verify_catches_unlisted_and_missing(self):
        write(self.out / "extra.bin", b"x")
        (self.out / "streams.jsonl").unlink()
        self.assertEqual(sorted(package.verify_package(self.out)), ["extra.bin", "streams.jsonl"])

    def test_faults_and_gpu_files_travel(self):
        run = self.tmp / "run"
        (run / "gpu.json").write_text('{"label": "test"}')
        faults = self.tmp / "faults.json"
        faults.write_text('{"F1": {"caught": true}}')
        out = self.tmp / "with-faults"
        package.build_package(run, None, out, {}, faults=faults)
        self.assertEqual(package.verify_package(out), [])
        self.assertTrue((out / "gpu.json").is_file())
        self.assertTrue((out / "faults.json").is_file())

    def test_tampered_copy_leaves_the_package_alone(self):
        target = "streams/dcvc-rt/nvcr.fx.v1/akiyo_q21.nvcr"
        tampered = package.tampered_copy(self.out, self.tmp / "scratch", target)
        self.assertEqual(package.verify_package(tampered), [target])
        self.assertEqual(package.verify_package(self.out), [])

    def programs_for(self, second: bytes) -> list[str]:
        bundles = []
        for profile, data in (("qcif", b"{}"), ("cif", second)):
            bundle = self.tmp / f"b-{profile}"
            write(bundle / "normative" / "p.fxprog.json", data)
            bundles.append({"codec": "dcvc-uf", "profile": profile, "bundle_dir": str(bundle)})
        bundles_json = self.tmp / "two.json"
        bundles_json.write_text(json.dumps(bundles))
        out = self.tmp / f"pkg-{len(second)}"
        package.build_package(self.tmp / "run", bundles_json, out, {})
        return sorted(p.name for p in (out / "programs").iterdir())

    def test_identical_programs_ship_once_per_codec(self):
        self.assertEqual(self.programs_for(b"{}"), ["dcvc-uf"])
        self.assertEqual(self.programs_for(b"{ }"), ["dcvc-uf-cif", "dcvc-uf-qcif"])

    def test_sums_cover_every_file(self):
        listed = {line.split("  ", 1)[1] for line in (self.out / "SHA256SUMS").read_text().splitlines()}
        files = {p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.is_file()}
        self.assertEqual(listed, files - {"SHA256SUMS"})


if __name__ == "__main__":
    unittest.main()
