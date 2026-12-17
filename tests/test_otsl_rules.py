#!/usr/bin/env python3
"""Unit tests for the OTSL syntax validator (otsl_rules.check)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otsl_rules import check


def table(cols, rows, tokens):
    """tokens: flat row-major list incl. one 'nl' per row."""
    return {"cols": cols, "rows": rows,
            "cells": [{"token": t, "text": "x" if t == "fcel" else ""} for t in tokens]}


class TestValid(unittest.TestCase):
    def test_plain_grid(self):
        self.assertEqual(check(table(2, 2, ["fcel", "fcel", "nl", "fcel", "fcel", "nl"])), [])

    def test_horizontal_merge(self):
        # row 1: fcel followed by lcel
        self.assertEqual(check(table(2, 2, ["fcel", "fcel", "nl", "fcel", "lcel", "nl"])), [])

    def test_vertical_merge(self):
        # col 1 row 1 is ucel under a fcel
        self.assertEqual(check(table(2, 2, ["fcel", "fcel", "nl", "fcel", "ucel", "nl"])), [])

    def test_ucel_in_col0(self):
        self.assertEqual(check(table(2, 2, ["fcel", "fcel", "nl", "ucel", "fcel", "nl"])), [])

    def test_xcel_span(self):
        # 2x2 block: top-left fcel, its right+below xcel-covered, bottom-right xcel
        t = table(2, 2, ["fcel", "ecel", "nl", "ecel", "fcel", "nl"])
        t["cells"][1] = {"token": "lcel", "text": ""}   # covered horizontally
        t["cells"][3] = {"token": "ucel", "text": ""}   # covered vertically
        t["cells"][4] = {"token": "xcel", "text": ""}   # 2-D span
        self.assertEqual(check(t), [])


class TestInvalid(unittest.TestCase):
    def test_bad_token(self):
        t = {"cols": 1, "rows": 1,
             "cells": [{"token": "cell", "text": "x"}, {"token": "nl", "text": ""}]}
        self.assertTrue(any("bad tokens" in e for e in check(t)))

    def test_row_count_mismatch(self):
        errs = check(table(2, 3, ["fcel", "fcel", "nl", "fcel", "fcel", "nl"]))
        self.assertTrue(any("rows" in e for e in errs))

    def test_width_mismatch(self):
        errs = check(table(2, 1, ["fcel", "nl"]))
        self.assertTrue(any("row 0 has 1 entries, expected 2" in e for e in errs))

    def test_empty_fcel(self):
        t = table(1, 1, ["fcel", "nl"])
        t["cells"][0]["text"] = ""
        self.assertTrue(any("fcel" in e for e in check(t)))

    def test_nonempty_ecel(self):
        t = table(2, 1, ["fcel", "ecel", "nl"])
        t["cells"][1]["text"] = "oops"
        self.assertTrue(any("ecel" in e for e in check(t)))

    def test_R1_lcel_needs_left(self):
        # lcel at col 0 of row 1 (left neighbour missing)
        errs = check(table(2, 2, ["fcel", "fcel", "nl", "lcel", "fcel", "nl"]))
        self.assertTrue(any("R1" in e for e in errs))

    def test_R2_ucel_needs_up(self):
        # ucel at row 0 -> R4/R2
        errs = check(table(2, 2, ["ucel", "fcel", "nl", "fcel", "fcel", "nl"]))
        self.assertTrue(errs)

    def test_R4_no_ucel_row0(self):
        # ucel at row 0 is rejected (validator labels it R2-at-row-0)
        errs = check(table(2, 2, ["fcel", "ucel", "nl", "fcel", "fcel", "nl"]))
        self.assertTrue(any("row 0" in e for e in errs))

    def test_R5_no_lcel_col0(self):
        errs = check(table(2, 2, ["fcel", "fcel", "nl", "lcel", "fcel", "nl"]))
        self.assertTrue(any(("R5" in e or "R1" in e) for e in errs))

    def test_bad_cols_rows(self):
        self.assertTrue(check({"cols": 0, "rows": 1, "cells": []}))
        self.assertTrue(check({"cols": "2", "rows": 1, "cells": []}))


if __name__ == "__main__":
    unittest.main(verbosity=2)