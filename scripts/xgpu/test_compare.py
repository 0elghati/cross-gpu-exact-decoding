import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np

import compare


def stream(codec="dcvc-rt", numerics="nvcr.fx.v1", frames=3, encoder_gpu="A"):
    return {"id": f"{codec}/{numerics}/s_q21", "codec": codec, "numerics": numerics, "frames": frames,
            "width": 16, "height": 16, "stream_sha256": "s", "encoder_gpu": encoder_gpu, "encode": {"exit": 0}}


def decode(frames=3, exit=0, salt="", psnr_y=40.0, units=None, matches=True, gpu="B", role="cross", repeat=1,
           sha="s", stream_id="dcvc-rt/nvcr.fx.v1/s_q21"):
    record = {"stream": stream_id, "gpu": gpu, "role": role, "repeat": repeat, "stream_sha256": sha,
              "exit": exit, "frames_written": frames, "leftover_bytes": 0,
              "stderr_tail": "" if exit == 0 else "nvcr: dcvcrt.rans: malformed bitstream",
              "plane_hashes": [[f"y{i}{salt}", f"u{i}{salt}", f"v{i}{salt}"] for i in range(frames)],
              "psnr": [[psnr_y, 45.0, 45.0] for _ in range(frames)], "trace": None}
    if units is not None:
        record["trace"] = {"exit": 0, "units": [{"unit": i, "digest": d} for i, d in enumerate(units)],
                           "yuv_matches_cli": matches}
    return record


class Fx(unittest.TestCase):
    def test_fx_pass(self):
        verdict = compare.classify_fx(stream(), decode(), decode())
        self.assertEqual(verdict["verdict"], "pass", verdict["reasons"])
        self.assertEqual((verdict["p_frames_identical"], verdict["p_frames_total"]), (2, 2))

    def test_fx_exit_fails(self):
        verdict = compare.classify_fx(stream(), decode(), decode(exit=1))
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(any("exit 1" in reason for reason in verdict["reasons"]))

    def test_fx_short_fails(self):
        verdict = compare.classify_fx(stream(), decode(), decode(frames=2))
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(any("2 of 3" in reason for reason in verdict["reasons"]))

    def test_fx_partial_frame_fails(self):
        cross = decode()
        cross["leftover_bytes"] = 10
        self.assertEqual(compare.classify_fx(stream(), decode(), cross)["verdict"], "fail")

    def test_fx_iframe_hash_fails(self):
        cross = decode()
        cross["plane_hashes"][0][1] = "other"
        verdict = compare.classify_fx(stream(), decode(), cross)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("frame 0 plane u differs", verdict["reasons"])

    def test_fx_uf_digest_fails_at_unit(self):
        verdict = compare.classify_fx(stream("dcvc-uf"), decode(units=["a", "b", "c"]),
                                      decode(units=["a", "x", "c"]))
        self.assertEqual(verdict["verdict"], "fail")
        self.assertIn("unit 1 entropy digest differs", verdict["reasons"])

    def test_fx_p_frames_may_differ(self):
        cross = decode()
        cross["plane_hashes"][2][0] = "fp16"
        verdict = compare.classify_fx(stream(), decode(), cross)
        self.assertEqual(verdict["verdict"], "pass")
        self.assertEqual(verdict["p_frames_identical"], 1)

    def test_harness_disagreement_fails(self):
        verdict = compare.classify_fx(stream("dcvc-uf"), decode(units=["a"]), decode(units=["a"], matches=False))
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(any("trace tool" in reason for reason in verdict["reasons"]))

    def test_incomplete_reference_fails(self):
        verdict = compare.classify_fx(stream(), decode(exit=1), decode())
        self.assertEqual(verdict["verdict"], "fail")


    def test_fx_unreadable_trace_fails(self):
        cross = decode(units=["a"])
        cross["trace"].update(units=[], error="truncated trace")
        verdict = compare.classify_fx(stream("dcvc-uf"), decode(units=["a"]), cross)
        self.assertEqual(verdict["verdict"], "fail")
        self.assertTrue(any("unreadable" in reason for reason in verdict["reasons"]))


class Native(unittest.TestCase):
    def native(self):
        return stream(numerics="native")

    def test_native_unstable(self):
        verdict = compare.classify_native(self.native(), [decode(), decode(salt="!")], decode())
        self.assertEqual(verdict["category"], "unstable_on_own_gpu")
        verdict = compare.classify_native(self.native(), [decode(exit=1), decode(exit=1)], decode())
        self.assertEqual(verdict["category"], "unstable_on_own_gpu")

    def test_native_bit_exact(self):
        verdict = compare.classify_native(self.native(), [decode(), decode()], decode())
        self.assertEqual(verdict["category"], "bit_exact")

    def test_native_completed_not_bit_exact(self):
        cross = decode(salt="'", psnr_y=39.0)
        cross["plane_hashes"][0] = decode()["plane_hashes"][0]
        verdict = compare.classify_native(self.native(), [decode(), decode()], cross)
        self.assertEqual((verdict["category"], verdict["first_bad_frame"]), ("completed_not_bit_exact", 1))

    def test_native_clean_failure(self):
        verdict = compare.classify_native(self.native(), [decode(), decode()], decode(frames=1, exit=1))
        self.assertEqual((verdict["category"], verdict["first_bad_frame"]), ("clean_failure", 1))
        verdict = compare.classify_native(self.native(), [decode(), decode()], decode(frames=0, exit=1))
        self.assertEqual(verdict["category"], "clean_failure")

    def test_native_incomplete_without_error(self):
        verdict = compare.classify_native(self.native(), [decode(), decode()], decode(frames=1))
        self.assertEqual((verdict["category"], verdict["first_bad_frame"]), ("incomplete_without_error", 1))

    def test_native_crash_is_not_clean(self):
        crashed = decode(frames=0, exit=-11)
        crashed["stderr_tail"] = ""
        self.assertEqual(compare.classify_native(self.native(), [decode(), decode()], crashed)["category"],
                         "crashed")

    def test_native_garbage_threshold(self):
        refs = [decode(psnr_y=40.0), decode(psnr_y=40.0)]
        at = decode(salt="'", psnr_y=35.0)
        self.assertEqual(compare.classify_native(self.native(), refs, at)["category"], "completed_not_bit_exact")
        below = copy.deepcopy(at)
        below["psnr"][1][0] = 34.9
        verdict = compare.classify_native(self.native(), refs, below)
        self.assertEqual((verdict["category"], verdict["first_bad_frame"]), ("silent_garbage", 1))
        failed = copy.deepcopy(below)
        failed["exit"] = 1
        self.assertEqual(compare.classify_native(self.native(), refs, failed)["category"], "silent_garbage")


class Verdicts(unittest.TestCase):
    def ref(self, repeat=1, gpu="A", **kw):
        return decode(gpu=gpu, role="reference", repeat=repeat, **kw)

    def one(self, streams, refs, crosses, allow_same_gpu=False):
        (verdict,) = compare.build_verdicts(streams, refs, crosses, allow_same_gpu)
        return verdict

    def test_valid_pairing_classified(self):
        self.assertEqual(self.one([stream()], [self.ref()], [decode()])["verdict"], "pass")

    def test_same_gpu_cross_refused_unless_allowed(self):
        self.assertEqual(self.one([stream()], [self.ref()], [decode(gpu="A")])["verdict"], "invalid_pairing")
        self.assertEqual(self.one([stream()], [self.ref()], [decode(gpu="A")], True)["verdict"], "pass")

    def test_other_bytes_refused(self):
        self.assertEqual(self.one([stream()], [self.ref()], [decode(sha="t")])["verdict"], "invalid_pairing")

    def test_reference_from_other_gpu_refused(self):
        self.assertEqual(self.one([stream()], [self.ref(gpu="C")], [decode()])["verdict"], "invalid_pairing")

    def test_missing_cross_reported(self):
        self.assertEqual(self.one([stream()], [self.ref()], [])["verdict"], "missing")

    def test_encode_failed_reported(self):
        failed = stream()
        failed["encode"]["exit"] = 1
        self.assertEqual(self.one([failed], [], [])["verdict"], "encode_failed")

    def test_duplicate_cross_flagged(self):
        self.assertEqual(self.one([stream()], [self.ref()], [decode(), decode()])["verdict"], "duplicate_records")

    def test_missing_second_reference(self):
        native = stream(numerics="native")
        sid = native["id"]
        verdict = self.one([native], [self.ref(stream_id=sid)], [decode(stream_id=sid)])
        self.assertEqual(verdict["category"], "missing_reference")

    def test_native_pairing_classified(self):
        native = stream(numerics="native")
        sid = native["id"]
        refs = [self.ref(1, stream_id=sid), self.ref(2, stream_id=sid)]
        self.assertEqual(self.one([native], refs, [decode(stream_id=sid)])["category"], "bit_exact")


class PictureStats(unittest.TestCase):
    def test_p_picture_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.yuv", Path(tmp) / "b.yuv"
            data = np.full((2, 16 * 16 * 3 // 2), 100, dtype=np.uint8)
            a.write_bytes(data.tobytes())
            data[1, 0] = 101
            b.write_bytes(data.tobytes())
            stats = compare.p_picture_stats(a, b, 16, 16)
            self.assertEqual(stats["max_abs_diff"], 1)
            self.assertEqual(len(stats["psnr_between"]), 2)


if __name__ == "__main__":
    unittest.main()
