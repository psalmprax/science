"""Independent fixture controls for the audit-only comparator."""

import copy
import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

from scripts.artcog_semantic import _fixtures, compare_claim, main


class SemanticTests(unittest.TestCase):
    def test_controls(self):
        for name, reference, candidate, expected in _fixtures():
            with self.subTest(name=name):
                result = compare_claim(reference, candidate)
                self.assertEqual(result["verdict"], expected)
                self.assertIsNone(result["proof_verdict"])

    def test_bound_and_free_are_distinct(self):
        _, r, c, _ = next(_fixtures())
        c["assumptions"][0]["left"] = {"kind": "free", "name": "global", "type": "Nat"}
        self.assertEqual(compare_claim(r, c)["field"], "assumptions")
        c["assumptions"][0]["left"]["name"] = "u"
        self.assertEqual(compare_claim(r, c)["verdict"], "review_required")

    def test_free_identity_retained(self):
        _, r, c, _ = next(_fixtures())
        for record, name in [(r, "global1"), (c, "global2")]:
            record["assumptions"][0]["left"] = {"kind": "free", "type": "Nat", "name": name}
        self.assertEqual(compare_claim(r, c)["verdict"], "changed_statement")

    def test_unknown_node_rejected_even_if_same_on_both(self):
        _, r, c, _ = next(_fixtures())
        r["conclusion"] = c["conclusion"] = {"op": "unknown"}
        self.assertEqual(compare_claim(r, c)["verdict"], "review_required")

    def test_invalid_natural_literal(self):
        _, r, c, _ = next(_fixtures())
        for value in (True, -1, 1.0, "7"):
            c["conclusion"]["right"]["right"]["value"] = value
            self.assertEqual(compare_claim(r, c)["verdict"], "review_required")

    def test_no_mutation(self):
        _, r, c, _ = next(_fixtures())
        before = copy.deepcopy((r, c))
        compare_claim(r, c)
        self.assertEqual((r, c), before)

    def test_fixture_failure_is_nonzero(self):
        _, r, c, _ = next(_fixtures())
        with patch(
            "scripts.artcog_semantic._fixtures",
            return_value=iter([("bad", r, c, "changed_statement")]),
        ):
            with redirect_stdout(StringIO()) as buf:
                self.assertEqual(main(["--self-test"]), 1)
            self.assertFalse(json.loads(buf.getvalue())["checks_passed"])

    def test_cli(self):
        for arg, code, mode in [("--self-test", 0, "fixture"), ("--study", 2, "study")]:
            buf = StringIO()
            with redirect_stdout(buf):
                status = main([arg])
            self.assertEqual(status, code)
            self.assertEqual(json.loads(buf.getvalue())["mode"], mode)


if __name__ == "__main__":
    unittest.main()
