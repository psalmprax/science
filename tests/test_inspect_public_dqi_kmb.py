import hashlib
import struct
import tempfile
import unittest
from pathlib import Path

from scripts.inspect_public_dqi_kmb import MAGIC, inspect


def sample(fault=None):
    names = [f"S{i}" for i in range(70)] + [f"E{i}" for i in range(4095)]
    if fault == "duplicate":
        names[-1] = names[-2]
    h = MAGIC + struct.pack("<4I9Q", 2, 889, 49140, 4165, 1, 0, 0, 1, 0, 0, 0, 0, 0)
    out = bytearray(h)
    for i, name in enumerate(names):
        b = name.encode()
        v = list(range((i if i < 70 else i - 70) * 12, (i if i < 70 else i - 70) * 12 + 12))
        if i < 70:
            v = [x | 0x80000000 for x in v]
        s = struct.pack("<2I", len(b), 12) + b + struct.pack("<12I", *v)
        out += struct.pack("<QQ", 0, len(s)) + s
    for k in range(1, 12):
        data = (
            bytes((17,))
            if k == 1
            else struct.pack("<I", 889 if fault == "operand" else 888)
            if k == 7
            else b""
        )
        out += struct.pack("<QQ", k, len(data)) + data
    return bytes(out[:-1] if fault == "truncated" else out)


class StaticTests(unittest.TestCase):
    def test_complete_static_shape(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "shape.kmb"
            b = sample()
            p.write_bytes(b)
            r = inspect(p, hashlib.sha256(b).hexdigest())
            self.assertEqual(r["scratch_wires"], 49)
            self.assertEqual(r["num_ops"], 1)

    def test_mutated_shapes_rejected(self):
        for fault in ("duplicate", "operand", "truncated", "digest"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as d:
                p = Path(d) / "shape.kmb"
                b = sample(fault)
                p.write_bytes(b)
                expected = "0" * 64 if fault == "digest" else hashlib.sha256(b).hexdigest()
                with self.assertRaises(ValueError):
                    inspect(p, expected)


if __name__ == "__main__":
    unittest.main()
