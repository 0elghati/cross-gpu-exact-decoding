import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import uf_fx_plans

STAGES = {"stages": {"i_encoder": [
    {"name": "q_enc", "profile": {"min": [1, 384, 1, 1], "opt": [1, 384, 1, 1], "max": [1, 384, 1, 1]}},
    {"name": "frame", "profile": {"min": [1, 3, 64, 64], "opt": [1, 3, 144, 176], "max": [1, 3, 144, 176]}},
]}}
FRAMES = {"min": [64, 64], "opt": [176, 144], "max": [176, 144]}
RANGED = {"i_prior": {"z_fixed": [[128, 1, 1], [128, 3, 3], [128, 3, 3]]}}


def executable(path: Path, body: str) -> Path:
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(0o755)
    return path


class Frames(unittest.TestCase):
    def test_frames_are_the_i_encoder_frame_profile_as_width_height(self):
        self.assertEqual(uf_fx_plans.frames(STAGES), FRAMES)


class Commands(unittest.TestCase):
    def test_plan_commands_point_at_this_machines_files(self):
        records = [["--onnx=p_display.onnx", "--saveEngine=p_display.plan", "--minShapes=feature:1x512x8x8",
                    "--stronglyTyped"]]
        (name, argv), = uf_fx_plans.plan_commands(records, Path("/kit/qcif"), Path("/b"), "trtexec")
        self.assertEqual(name, "p_display.plan")
        self.assertEqual(argv, ["trtexec", "--onnx=/kit/qcif/p_display.onnx", "--saveEngine=/b/p_display.plan",
                                "--minShapes=feature:1x512x8x8", "--stronglyTyped"])

    def test_plan_commands_refuse_a_record_without_an_engine(self):
        with self.assertRaises(ValueError):
            uf_fx_plans.plan_commands([["--onnx=a.onnx"]], Path("/k"), Path("/b"), "trtexec")


class Build(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bundle, self.kit, self.src = root / "bundle", root / "kit", root / "src"
        self.bundle.mkdir()
        (self.bundle / "stages.json").write_text(json.dumps(STAGES))
        (self.bundle / "engine_manifest.json").write_text(json.dumps({"files": {"a.plan": "0"}}))
        self.kit.mkdir()
        (self.kit / "p_display.onnx").write_bytes(b"graph")
        (self.kit / "trtexec.json").write_text(json.dumps(
            [["--onnx=p_display.onnx", "--saveEngine=p_display.plan", "--stronglyTyped"]]))
        (self.kit / "fx.json").write_text(json.dumps({"frames": FRAMES, "ranged": RANGED}))
        backends = self.src / "scripts" / "backends"
        backends.mkdir(parents=True)
        self.calls = root / "fx_calls.json"
        (backends / "fx_bundle.py").write_text(
            "import json\n"
            "def add_fx_plans(bundle, programs, nvcr_fx_plans, ranged):\n"
            f"    open({str(self.calls)!r}, 'w').write(json.dumps([str(bundle), str(programs), str(nvcr_fx_plans), ranged]))\n")
        self.trtexec = executable(root / "trtexec", (
            "import sys\n"
            "engine = next(a for a in sys.argv if a.startswith('--saveEngine=')).split('=', 1)[1]\n"
            "open(engine, 'wb').write(b'plan for ' + ' '.join(sys.argv[1:]).encode())\n"))

    def tearDown(self):
        self.tmp.cleanup()

    def run_it(self, trtexec=None):
        uf_fx_plans.add_uf_fx_plans(self.bundle, self.kit, Path("/programs"), Path("/nvcr-fx-plans"), self.src,
                                    str(trtexec or self.trtexec))

    def test_builds_the_fp16_plans_lists_them_and_adds_the_fx_plans_over_the_recorded_shapes(self):
        self.run_it()
        plan = self.bundle / "p_display.plan"
        self.assertIn(f"--onnx={self.kit / 'p_display.onnx'}".encode(), plan.read_bytes())
        files = json.loads((self.bundle / "engine_manifest.json").read_text())["files"]
        self.assertEqual(files, {"a.plan": "0", "p_display.plan": hashlib.sha256(plan.read_bytes()).hexdigest()})
        self.assertEqual(json.loads(self.calls.read_text()),
                         [str(self.bundle), "/programs", "/nvcr-fx-plans", RANGED])

    def test_refuses_a_bundle_built_for_other_frame_sizes(self):
        stages = json.loads(json.dumps(STAGES))
        stages["stages"]["i_encoder"][1]["profile"]["max"] = [1, 3, 288, 352]
        (self.bundle / "stages.json").write_text(json.dumps(stages))
        with self.assertRaises(SystemExit):
            self.run_it()
        self.assertFalse((self.bundle / "p_display.plan").exists())
        self.assertFalse(self.calls.exists())

    def test_a_failed_trtexec_stops_before_the_manifest_and_fx_plans(self):
        failing = executable(Path(self.tmp.name) / "failing", "import sys\nprint('no GPU')\nsys.exit(1)\n")
        with self.assertRaises(SystemExit):
            self.run_it(failing)
        self.assertEqual(json.loads((self.bundle / "engine_manifest.json").read_text())["files"], {"a.plan": "0"})
        self.assertFalse(self.calls.exists())


if __name__ == "__main__":
    unittest.main()
