#!/usr/bin/env python3
"""Agent-loop tests: draft validation, correction prompts, repeat-nudge, convergence.

The chat endpoint is mocked, so the loop's decisions are deterministic.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import server

VALID = {"cols": 1, "rows": 1,
         "cells": [{"token": "fcel", "text": "a"}, {"token": "nl", "text": ""}]}
INVALID_ROW_WIDTH = {"cols": 1, "rows": 1,
                     "cells": [{"token": "fcel", "text": "a"},
                               {"token": "fcel", "text": "b"},
                               {"token": "nl", "text": ""}]}
INVALID_OTHER = {"cols": 2, "rows": 1,
                 "cells": [{"token": "fcel", "text": "x"},
                           {"token": "ucel", "text": ""},   # row 0 ucel: illegal
                           {"token": "nl", "text": ""}]}


def fake_chat(replies):
    """Return (fake_chat, calls); replies[i] is used for call i, last one repeats.
    Snapshots each messages list (the loop mutates it in place afterwards)."""
    calls = []

    def fake(messages, model, with_tools=True):
        calls.append(list(messages))
        r = replies[min(len(calls) - 1, len(replies) - 1)]
        return {"role": "assistant",
                "content": r if isinstance(r, str) else json.dumps(r)}
    return fake, calls


class LoopTests(unittest.TestCase):
    def setUp(self):
        self._orig = server.chat

    def tearDown(self):
        server.chat = self._orig

    def test_draft_valid_converges_immediately(self):
        server.chat, calls = fake_chat([VALID])
        out = server.extract_table("aGk=", "m")
        self.assertTrue(out["ok"])
        self.assertEqual(out["steps"], 1)          # draft only (re-check is free)

    def test_draft_invalid_then_valid_correction(self):
        server.chat, calls = fake_chat([INVALID_ROW_WIDTH, VALID])
        out = server.extract_table("aGk=", "m")
        self.assertTrue(out["ok"])
        self.assertEqual(out["steps"], 2)          # draft + 1 correction
        # the correction turn must carry the validator errors
        nudge = calls[1][-1]["content"]
        self.assertIn("validator rejected", nudge)

    def test_repeated_reply_triggers_stricter_nudge(self):
        server.chat, calls = fake_chat([INVALID_ROW_WIDTH])   # same reply forever
        out = server.extract_table("aGk=", "m")
        self.assertFalse(out["ok"])
        budget = int(os.environ.get("OTSL_MAX_STEPS", "6"))
        self.assertEqual(out["steps"], budget)     # exhausted, no early stop
        nudges = [m["content"] for m in calls[-1]
                  if m["role"] == "user" and "SAME invalid JSON" in m.get("content", "")]
        self.assertTrue(nudges, "repeat-nudge message never sent")

    def test_changed_reply_uses_normal_correction_prompt(self):
        server.chat, calls = fake_chat([INVALID_ROW_WIDTH, INVALID_OTHER])
        out = server.extract_table("aGk=", "m")
        self.assertFalse(out["ok"])
        nudge = calls[1][-1]["content"]
        self.assertIn("validator rejected", nudge)
        self.assertNotIn("SAME invalid JSON", nudge)

    def test_unparseable_draft_gets_json_demand(self):
        server.chat, calls = fake_chat(["sorry, I cannot read this", VALID])
        out = server.extract_table("aGk=", "m")
        self.assertTrue(out["ok"])
        self.assertIn("not a JSON object", str(calls[1][-1]))

    def test_tool_call_validation_path(self):
        """Model calls validate_otsl with a valid candidate -> converge."""
        calls = []

        def fake(messages, model, with_tools=True):
            calls.append(list(messages))
            if len(calls) == 1:                     # draft: invalid
                return {"role": "assistant", "content": json.dumps(INVALID_ROW_WIDTH)}
            if len(calls) == 2:                     # tool call with a valid fix
                return {"role": "assistant", "content": "",
                        "tool_calls": [{"id": "c1", "type": "function",
                                       "function": {"name": "validate_otsl",
                                                    "arguments": json.dumps({"json": VALID})}}]}
            return {"role": "assistant", "content": json.dumps(VALID)}
        server.chat = fake
        out = server.extract_table("aGk=", "m")
        self.assertTrue(out["ok"])
        self.assertEqual(out["steps"], 2)          # draft + tool-validated fix

    def test_tool_call_invalid_gets_errors_back(self):
        calls = []

        def fake(messages, model, with_tools=True):
            calls.append(list(messages))
            if len(calls) == 1:
                return {"role": "assistant", "content": json.dumps(INVALID_ROW_WIDTH)}
            if len(calls) == 2:
                return {"role": "assistant", "content": "",
                        "tool_calls": [{"id": "c1", "type": "function",
                                       "function": {"name": "validate_otsl",
                                                    "arguments": json.dumps(
                                                        {"json": INVALID_OTHER})}}]}
            if len(calls) == 3:
                tool_msg = calls[2][-1]
                self.assertEqual(tool_msg["role"], "tool")
                self.assertIn('"valid": false', tool_msg["content"])  # errors returned
                return {"role": "assistant", "content": json.dumps(VALID)}
            return {"role": "assistant", "content": json.dumps(VALID)}
        server.chat = fake
        out = server.extract_table("aGk=", "m")
        self.assertTrue(out["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)