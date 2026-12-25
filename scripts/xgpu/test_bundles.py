import hashlib
import tarfile
import tempfile
import unittest
from pathlib import Path

import bundles


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def make_archive(root: Path, name: str, files: dict[str, bytes], sidecar_ok: bool = True) -> Path:
    """An archive laid out like NVCR's: <name>/<codec>/engine_manifest.json and friends."""
    source = root / "src"
    for relative, data in files.items():
        write(source / name / "dcvcuf" / relative, data)
    archive = root / f"{name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(source / name, arcname=name)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if not sidecar_ok:
        digest = "0" * 64
    (root / f"{name}.tar.gz.sha256").write_text(f"{digest}  {name}.tar.gz\n")
    return archive


class TreeDigest(unittest.TestCase):
    def test_tree_sha256_changes_with_one_byte(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for tree in (a, b):
                write(tree / "x.json", b"{}")
                write(tree / "sub" / "w.fxw", b"\x00\x01\x02")
            self.assertEqual(bundles.tree_sha256(a), bundles.tree_sha256(b))
            write(b / "sub" / "w.fxw", b"\x00\x01\x03")
            self.assertNotEqual(bundles.tree_sha256(a), bundles.tree_sha256(b))


class Extract(unittest.TestCase):
    FILES = {
        "engine_manifest.json": b'{"profile": "qcif"}',
        "a.plan": b"native",
        "a.fx.plan": b"fx",
        "a.fx.plan.json": b"{}",
        "normative/p.fxprog.json": b"{}",
    }

    def test_extract_rejects_bad_archive_sha256(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = make_archive(Path(tmp), "bundle-qcif", self.FILES, sidecar_ok=False)
            with self.assertRaises(ValueError):
                bundles.extract_bundle(archive, Path(tmp) / "out" / "dcvc-uf-qcif")

    def test_extract_lists_fx_and_native_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = make_archive(Path(tmp), "bundle-qcif", self.FILES)
            out = Path(tmp) / "out" / "dcvc-uf-qcif"
            record = bundles.extract_bundle(archive, out)
            self.assertEqual(record["fx_plans"], ["a.fx.plan"])
            self.assertEqual(record["native_plans"], ["a.plan"])
            self.assertRegex(record["normative_tree_sha256"], r"^[0-9a-f]{64}$")
            self.assertEqual(Path(record["bundle_dir"]), out)
            self.assertTrue((out / "engine_manifest.json").is_file())


class Describe(unittest.TestCase):
    def test_describe_bundles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for relative, data in Extract.FILES.items():
                write(root / "dcvc-uf-qcif" / relative, data)
            write(root / "notes.txt", b"not a bundle")
            (record,) = bundles.describe_bundles(root)
            self.assertEqual((record["codec"], record["profile"]), ("dcvc-uf", "qcif"))
            self.assertEqual((record["fx_plans"], record["native_plans"]), (["a.fx.plan"], ["a.plan"]))
            self.assertRegex(record["normative_tree_sha256"], r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
