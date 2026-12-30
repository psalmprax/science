"""Regression controls for the R27 audit-only symbolic verifier."""

import copy
import unittest

from apedp_dyn.measured_projection_certificate import verify_measured_projection


def fixture():
    # Four inputs; measure x3, preserve x0 and x1, and update x2 by x0*x1.
    # HMR on the zero scratch creates an independent mask of the original
    # measurement bit, then the actual discard contributes its outcome.
    schedule = {
        "peak": 5,
        "terms": [(1, 2, 4)],
        "linear_outputs": [1, 2, 4, 8],
        "source_survivors": [0, 1, 2],
        "source_measurements": [(3, 0)],
    }
    trace = [{"index": 0, "start": 2, "end": 4}]
    ops = [
        ("HMR", (4,), 10, None),
        ("Z", (3,), None, 10),
        ("HMR", (3,), 11, None),
        ("CCX", (0, 1, 2), None, None),
        ("BIT_STORE0", (), 0, None),
        ("BIT_INVERT", (), 0, 10),
        ("BIT_INVERT", (), 0, 11),
    ]
    return schedule, trace, ops


class MeasuredProjectionCertificateTests(unittest.TestCase):
    def test_valid_measurement_and_product(self):
        s, t, o = fixture()
        r = verify_measured_projection(4, 4, 5, s, t, o)
        self.assertTrue(r["verified"])
        self.assertEqual(
            (r["width"], r["independent_hmr_outcomes"], r["original_measurement_rank"]), (5, 2, 1)
        )

    def test_impossible_footprint(self):
        s = {
            "peak": 1,
            "terms": [],
            "linear_outputs": [1, 2],
            "source_survivors": [0, 1],
            "source_measurements": [],
        }
        with self.assertRaises(AssertionError):
            verify_measured_projection(2, 2, 3, s, [], [])

    def test_extra_gate_operands_are_not_ignored(self):
        s = {
            "peak": 2,
            "terms": [],
            "linear_outputs": [1],
            "source_survivors": [0],
            "source_measurements": [],
        }
        with self.assertRaises(AssertionError):
            verify_measured_projection(1, 1, 2, s, [], [("X", (0, 1), None, None)] * 2)

    def test_output_interface_and_symbol_namespace(self):
        s, t, o = fixture()
        for key, value in [
            ("source_survivors", [0, 0, 2]),
            ("source_measurements", [(2, 0)]),
            ("linear_outputs", [1, 2, 4, 1 << 5]),
            ("terms", [(1 << 5, 2, 4)]),
            ("terms", [(1, 2, 1 << 4)]),
            ("peak", 3),
        ]:
            bad = copy.deepcopy(s)
            bad[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(AssertionError):
                verify_measured_projection(4, 4, 5, bad, t, o)
        for const, offset in [(3, 5), (4, 4), (4, 3)]:
            with self.subTest(const=const, offset=offset), self.assertRaises(AssertionError):
                verify_measured_projection(4, const, offset, s, t, o)

    def test_gate_contract_and_trace(self):
        s, t, o = fixture()
        for gate in [
            ("HMR", (4,), -1, None),
            ("HMR", (4,), 10, 10),
            ("HMR", (4, 3), 10, None),
            ("Z", (3,), 1, 10),
            ("CCX", (0, 0, 2), None, None),
            ("X", (5,), None, None),
            ("BIT_STORE0", (), None, None),
        ]:
            bad = o.copy()
            bad[0] = gate
            with self.subTest(gate=gate), self.assertRaises(AssertionError):
                verify_measured_projection(4, 4, 5, s, t, bad)
        for trace in [
            [{"start": -1, "end": 4}],
            [{"start": 2, "end": 8}],
            [{"start": 4, "end": 2}],
            [{"index": 1, "start": 2, "end": 4}],
        ]:
            with self.subTest(trace=trace), self.assertRaises(AssertionError):
                verify_measured_projection(4, 4, 5, s, trace, o)

    def test_strict_text_replay_parser(self):
        from scripts.replay_r27_measured_projection import parse_kmx

        self.assertEqual(
            parse_kmx("HMR q4 b10\nZ q3 if b10\n"), [("HMR", (4,), 10, None), ("Z", (3,), None, 10)]
        )
        for line in (
            "X q0 q1",
            "Z q0 extra if b10",
            "HMR q0 if b10",
            "BIT_INVERT b0 if b-2",
            "Z x0 if b1",
        ):
            with self.subTest(line=line), self.assertRaises(ValueError):
                parse_kmx(line)

    def test_actual_phase_or_value_change_is_rejected(self):
        s, t, o = fixture()
        for idx, replacement in [(1, ("NEG", (), None, 10)), (3, ("CCX", (0, 2, 1), None, None))]:
            bad = o.copy()
            bad[idx] = replacement
            with self.subTest(idx=idx), self.assertRaises(AssertionError):
                verify_measured_projection(4, 4, 5, s, t, bad)
        with self.assertRaises(AssertionError):
            verify_measured_projection(4, 4, 5, s, t, [*o, ("X", (0,), None, None)])


if __name__ == "__main__":
    unittest.main()
