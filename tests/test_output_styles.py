#!/usr/bin/env python3
"""Output-style contract tests for the extraction endpoint.

Mock the model (extract_table) so every style, status code and error shape is
deterministic — no LLM server needed. Verifies the contract: the response BODY
is the chosen output style (markdown = pure text, html = rendered page,
json/all = JSON), errors are always JSON.
"""
import base64
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import server

B64 = base64.b64encode(b"fake-image-bytes").decode()
GOOD_TABLE = {"cols": 2, "rows": 2, "cells": [
    {"token": "fcel", "text": "a"}, {"token": "fcel", "text": "b"},
    {"token": "nl", "text": ""},
    {"token": "fcel", "text": "c"}, {"token": "ecel", "text": ""},
    {"token": "nl", "text": ""}]}


def ok_out(table=GOOD_TABLE):
    return {"ok": True, "table": table, "steps": 2, "errors": []}


class StyleContract(unittest.TestCase):
    def setUp(self):
        self._orig_extract = server.extract_table
        self._orig_resolve = server.resolve_model
        server.resolve_model = lambda requested=None: "test-model"

    def tearDown(self):
        server.extract_table = self._orig_extract
        server.resolve_model = self._orig_resolve

    def call(self, style, body=None, content_type="application/json"):
        server.extract_table = lambda img, model: ok_out()
        body = body if body is not None else json.dumps({"image": B64}).encode()
        return server.handle_extraction(body, content_type, style)

    # -- markdown: the body IS the table, plain text, no JSON wrapper ---------
    def test_markdown_is_pure_text(self):
        r = self.call("markdown")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/markdown", r.media_type)
        text = r.body.decode()
        self.assertTrue(text.startswith("| a | b |"))
        self.assertIn("| c |  |", text)
        self.assertNotIn("cells", text)          # no JSON keys leaked
        self.assertNotIn('"ok"', text)

    def test_markdown_via_output_override(self):
        server.extract_table = lambda img, model: ok_out()
        body = json.dumps({"image": B64, "output": "markdown"}).encode()
        # handle_extraction only overrides when passed explicitly
        r = server.handle_extraction(body, "application/json", "json",
                                     output_override="markdown")
        self.assertIn("text/markdown", r.media_type)

    # -- json: default contract ------------------------------------------------
    def test_json_shape(self):
        r = self.call("json")
        payload = json.loads(r.body)
        self.assertTrue(payload["ok"])
        self.assertEqual(sorted(payload.keys()),
                         ["cells", "cols", "meta", "ok", "rows"])
        self.assertNotIn("table_markdown", payload)
        self.assertEqual(payload["meta"]["model"], "test-model")

    # -- html: rendered page ------------------------------------------------------
    def test_html_is_rendered_page(self):
        r = self.call("html")
        page = r.body.decode()
        self.assertEqual(r.status_code, 200)
        self.assertIn("<table", page)
        self.assertIn("data:image/jpeg;base64," + B64, page)
        self.assertIn("Original image", page)

    # -- all: json plus both renderings ------------------------------------------
    def test_all_contains_everything(self):
        r = self.call("all")
        payload = json.loads(r.body)
        self.assertEqual(sorted(payload.keys()),
                         ["cells", "cols", "meta", "ok", "rows",
                          "table_html", "table_markdown"])
        self.assertTrue(payload["table_markdown"].startswith("| a | b |"))
        self.assertIn("<table", payload["table_html"])
        self.assertNotIn("colspan", payload["table_html"])  # no merges in this grid

    # -- status codes and error shapes --------------------------------------------
    def test_not_converged_is_422_with_markdown_body(self):
        server.extract_table = lambda img, model: {
            "ok": False, "table": GOOD_TABLE, "steps": 6,
            "errors": ["row width mismatch"]}
        r = server.handle_extraction(json.dumps({"image": B64}).encode(),
                                     "application/json", "markdown")
        self.assertEqual(r.status_code, 422)
        self.assertTrue(r.body.decode().startswith("| a |"))

    def test_not_converged_json_is_422(self):
        server.extract_table = lambda img, model: {
            "ok": False, "table": GOOD_TABLE, "steps": 6,
            "errors": ["row width mismatch"]}
        r = server.handle_extraction(json.dumps({"image": B64}).encode(),
                                     "application/json", "json")
        self.assertEqual(r.status_code, 422)
        self.assertFalse(json.loads(r.body)["ok"])

    def test_invalid_style_is_400_json(self):
        r = self.call("xml")
        self.assertEqual(r.status_code, 400)
        self.assertIn("output must be one of", json.loads(r.body)["error"])

    def test_missing_image_is_400_json(self):
        r = server.handle_extraction(b"{}", "application/json", "markdown")
        self.assertEqual(r.status_code, 400)
        self.assertIn("missing 'image'", json.loads(r.body)["error"])

    def test_llm_failure_is_502_json(self):
        def boom(img, model):
            raise ConnectionError("upstream down")
        server.extract_table = boom
        r = server.handle_extraction(json.dumps({"image": B64}).encode(),
                                     "application/json", "markdown")
        self.assertEqual(r.status_code, 502)
        self.assertIn("upstream down", json.loads(r.body)["error"])

    def test_no_table_produced_markdown_falls_back_to_json_error(self):
        server.extract_table = lambda img, model: {
            "ok": False, "table": {}, "steps": 6, "errors": ["no json found"]}
        r = server.handle_extraction(json.dumps({"image": B64}).encode(),
                                     "application/json", "markdown")
        self.assertEqual(r.status_code, 422)
        self.assertIn("no table produced", json.loads(r.body)["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)