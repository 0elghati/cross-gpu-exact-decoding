import hashlib
import tempfile
import unittest
from pathlib import Path

import preflight


def write(path: Path, data: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def stream(codec: str, cls: str = "qcif", numerics: str = "nvcr.fx.v1", sequence: str = "akiyo",
           source_sha256: str = "0" * 64, size: int = 10) -> dict:
    return {"id": f"{codec}/{numerics}/{sequence}_q21", "codec": codec, "numerics": numerics, "sequence": sequence,
            "cls": cls, "path": f"streams/{codec}/{numerics}/{sequence}_q21.nvcr", "bytes": size,
            "source_sha256": source_sha256}


class Bundles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.programs, self.bundles = root / "programs", root / "bundles"
        for name in ("i_prior.fxprog.json", "i_prior.fxw", "fx_entropy.json"):
            write(self.programs / "dcvc-rt" / name, name.encode())
        self.bundle = self.bundles / "dcvc-rt-qcif"
        write(self.bundle / "engine_manifest.json", b"{}")
        write(self.bundle / "i_prior.fx.plan")
        for name in ("i_prior.fxprog.json", "i_prior.fxw", "fx_entropy.json"):
            write(self.bundle / "normative" / name, name.encode())

    def tearDown(self):
        self.tmp.cleanup()

    def problems(self, streams=None):
        return preflight.bundle_problems(self.bundles, self.programs, streams or [stream("dcvc-rt")])

    def test_a_bundle_holding_the_packages_programs_and_their_plans_passes(self):
        self.assertEqual(self.problems(), [])

    def test_a_missing_bundle_is_named(self):
        (problem,) = self.problems([stream("dcvc-rt"), stream("dcvc-rt", cls="hd")])
        self.assertIn("dcvc-rt-1080p", problem)

    def test_a_bundle_with_other_programs_is_named(self):
        write(self.bundle / "normative" / "i_prior.fxw", b"other weights")
        (problem,) = self.problems()
        self.assertIn("normative/ differs from programs/dcvc-rt", problem)

    def test_a_bundle_without_a_programs_fx_plan_is_named(self):
        (self.bundle / "i_prior.fx.plan").unlink()
        (problem,) = self.problems()
        self.assertIn("i_prior.fx.plan", problem)


class Trace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.package = self.root / "package"
        for s in (stream("dcvc-uf", size=30), stream("dcvc-uf", sequence="foreman", size=20), stream("dcvc-rt")):
            write(self.package / s["path"])

    def tearDown(self):
        self.tmp.cleanup()

    def tool(self, body: str) -> Path:
        path = write(self.root / "trace", ("#!/usr/bin/env python3\nimport sys\n" + body).encode())
        path.chmod(0o755)
        return path

    def problem(self, tool: Path):
        streams = [stream("dcvc-uf", size=30), stream("dcvc-uf", sequence="foreman", size=20), stream("dcvc-rt")]
        return preflight.trace_problem(tool, self.root / "bundles", self.package, streams, self.root / "scratch")

    def test_a_trace_tool_that_completes_the_smallest_fx_stream_passes(self):
        tool = self.tool("assert sys.argv[2].endswith('foreman_q21.nvcr')\nprint('COMPLETE units=2 frames=300')\n")
        self.assertIsNone(self.problem(tool))

    def test_an_unpatched_trace_tool_is_named(self):
        tool = self.tool("print('stream requires nvcr.fx.v1 normative stages')\nsys.exit(3)\n")
        self.assertIn("nvcr-dcvcuf-entropy-trace-fx.patch", self.problem(tool))


class Sources(unittest.TestCase):
    def test_missing_and_changed_sources_are_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = write(Path(tmp) / "akiyo.yuv", b"akiyo")
            changed = write(Path(tmp) / "foreman.yuv", b"foreman")
            streams = [stream("dcvc-rt", source_sha256=hashlib.sha256(b"akiyo").hexdigest()),
                       stream("dcvc-rt", sequence="foreman", source_sha256="1" * 64),
                       stream("dcvc-rt", sequence="crew", cls="cif")]
            sources = {"akiyo": good, "foreman": changed, "crew": Path(tmp) / "crew.yuv"}
            problems = preflight.source_problems(streams, sources)
            self.assertEqual(len(problems), 2)
            self.assertTrue(any("foreman" in p and "SHA-256" in p for p in problems))
            self.assertTrue(any("crew" in p and "missing" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
