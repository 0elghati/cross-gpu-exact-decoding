import struct
import tempfile
import unittest
from pathlib import Path

import uftrace


class Writer:
    """Emits the records of NVCR's tests/dcvcuf_entropy_trace.cpp TraceWriter (UFTR v1)."""

    def __init__(self):
        self.data = bytearray(b"UFTR" + struct.pack("<I", 1))

    def unit_begin(self, unit, frame_type, size):
        self.data += struct.pack("<BIBI", 1, unit, frame_type, size)

    def entropy(self, call, indexes, symbols, complete=True):
        self.data += struct.pack("<BBBQ", 2, call, int(complete), len(symbols))
        if call == 1:
            self.data += bytes(indexes)
        self.data += struct.pack(f"<{len(symbols)}b", *symbols)

    def stream_end(self, valid):
        self.data += struct.pack("<BB", 3, int(valid))

    def unit_end(self, ok, frames, code=0, message=b""):
        self.data += struct.pack("<BBIII", 4, int(ok), frames, code, len(message)) + message

    def trace_end(self, units, frames):
        self.data += struct.pack("<BIQ", 5, units, frames)


def two_units(y_index_of_unit_1=7):
    w = Writer()
    w.unit_begin(0, 0, 100)
    w.entropy(0, None, [1, -1, 0, 2, 0])
    w.entropy(1, [3, 4, 5, 6, 7, 8, 9], [0, 0, 1, -1, 0, 0, 3])
    w.stream_end(True)
    w.unit_end(True, 1)
    w.unit_begin(1, 1, 80)
    w.entropy(0, None, [0, 0])
    w.entropy(1, [y_index_of_unit_1, 2], [1, 0])
    w.stream_end(True)
    w.unit_end(True, 8)
    w.trace_end(2, 9)
    return bytes(w.data)


class Digests(unittest.TestCase):
    def write(self, tmp, name, data):
        path = Path(tmp) / name
        path.write_bytes(data)
        return path

    def test_digest_equal_for_equal_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = uftrace.unit_digests(self.write(tmp, "a", two_units()))
            b = uftrace.unit_digests(self.write(tmp, "b", two_units()))
            self.assertEqual(a, b)
            self.assertEqual([u["unit"] for u in a], [0, 1])
            self.assertEqual([u["frame_type"] for u in a], [0, 1])
            self.assertTrue(all(u["ok"] and u["end_valid"] for u in a))

    def test_one_index_byte_changes_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = uftrace.unit_digests(self.write(tmp, "a", two_units(7)))
            b = uftrace.unit_digests(self.write(tmp, "b", two_units(8)))
            self.assertEqual(a[0]["digest"], b[0]["digest"])
            self.assertNotEqual(a[1]["digest"], b[1]["digest"])

    def test_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            units = uftrace.unit_digests(self.write(tmp, "a", two_units()))
            self.assertEqual((units[0]["z_decisions"], units[0]["y_decisions"]), (5, 7))
            self.assertEqual((units[1]["z_decisions"], units[1]["y_decisions"]), (2, 2))
            self.assertEqual(uftrace.trace_totals(self.write(tmp, "b", two_units())), {"units": 2, "frames": 9})

    def test_unit_without_stream_end(self):
        w = Writer()
        w.unit_begin(0, 0, 10)
        w.unit_end(False, 0, 7, b"desync")
        w.trace_end(1, 0)
        with tempfile.TemporaryDirectory() as tmp:
            (unit,) = uftrace.unit_digests(self.write(tmp, "a", bytes(w.data)))
            self.assertIsNone(unit["end_valid"])
            self.assertFalse(unit["ok"])

    def test_truncated_trace_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                uftrace.unit_digests(self.write(tmp, "a", two_units()[:-20]))
            with self.assertRaises(ValueError):
                uftrace.unit_digests(self.write(tmp, "b", b"NOPE" + two_units()[4:]))


if __name__ == "__main__":
    unittest.main()
