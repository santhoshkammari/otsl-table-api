#!/usr/bin/env python3
"""Unit tests for the OTSL renderers (otsl_render)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from otsl_render import render_html, render_markdown


def table(cols, rows, cells):
    return {"cols": cols, "rows": rows, "cells": cells}


def cell(tok, text=""):
    return {"token": tok, "text": text}


class TestHtml(unittest.TestCase):
    def test_plain_grid(self):
        t = table(2, 2, [cell("fcel", "a"), cell("ecel"),
                        {"token": "nl", "text": ""},
                        cell("fcel", "b"), cell("ecel"), {"token": "nl", "text": ""}])
        h = render_html(t)
        self.assertEqual(h.count("<td"), 4)
        self.assertNotIn("colspan", h)
        self.assertNotIn("rowspan", h)

    def test_horizontal_merge(self):
        t = table(2, 1, [cell("fcel", "wide"), cell("lcel"), {"token": "nl", "text": ""}])
        h = render_html(t)
        self.assertIn('colspan="2"', h)
        self.assertEqual(h.count("<td"), 1)

    def test_vertical_merge(self):
        t = table(1, 2, [cell("fcel", "tall"), {"token": "nl", "text": ""},
                        cell("ucel"), {"token": "nl", "text": ""}])
        h = render_html(t)
        self.assertIn('rowspan="2"', h)
        self.assertEqual(h.count("<td"), 1)

    def test_two_dimensional_span(self):
        # 2x2 block: fcel origin, lcel right, ucel below, xcel corner
        t = table(2, 2, [cell("fcel", "block"), cell("lcel"), {"token": "nl", "text": ""},
                        cell("ucel"), cell("xcel"), {"token": "nl", "text": ""}])
        h = render_html(t)
        self.assertEqual(h.count("<td"), 1)
        self.assertIn('colspan="2"', h)
        self.assertIn('rowspan="2"', h)

    def test_escaping(self):
        t = table(1, 1, [cell("fcel", "<script>&"), {"token": "nl", "text": ""}])
        self.assertNotIn("<script>", render_html(t))
        self.assertIn("&lt;script&gt;", render_html(t))


class TestMarkdown(unittest.TestCase):
    def test_rows_and_separator(self):
        t = table(2, 2, [cell("fcel", "a"), cell("fcel", "b"), {"token": "nl", "text": ""},
                        cell("fcel", "c"), cell("ecel"), {"token": "nl", "text": ""}])
        md = render_markdown(t).splitlines()
        self.assertEqual(len(md), 3)  # 2 rows + 1 separator
        self.assertEqual(md[1], "|---|---|")
        self.assertIn("| a | b |", md[0])
        self.assertIn("| c |  |", md[2])

    def test_pipe_escaping(self):
        t = table(1, 1, [cell("fcel", "a|b"), {"token": "nl", "text": ""}])
        self.assertIn("a\\|b", render_markdown(t))


if __name__ == "__main__":
    unittest.main(verbosity=2)