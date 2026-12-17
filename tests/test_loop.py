#!/usr/bin/env python3
"""Agent-loop tests on the OpenAI Agents SDK refactor.

server.run_once(build_agent, items, max_turns) is the single SDK boundary, so we
fake it with scripted per-agent replies: the orchestration (draft -> correction
rounds -> repeat-nudge -> finalize) is tested deterministically, no LLM needed.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import server

B64 = "aGk="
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


def fake_run(scripts):
    """scripts: {agent_name: [reply, ...]} — last reply repeats. Records calls."""
    calls = []

    def run(build_agent, items, max_turns):
        agent = build_agent(None)          # builders only need the name at fake time
        script = scripts[agent.name]
        n = sum(1 for c in calls if c[0] == agent.name)
        calls.append((agent.name, items))
        return script[min(n, len(script) - 1)], list(items)
    return run, calls


def last_user(items):
    for m in reversed(items):
        if m.get("role") == "user":
            return str(m.get("content"))
    return ""


class LoopTests(unittest.TestCase):
    def setUp(self):
        self._orig = server.run_once
        os.environ.pop("OTSL_MAX_STEPS", None)
        os.environ.pop("OTSL_MAX_TURNS", None)

    def tearDown(self):
        server.run_once = self._orig

    def patch(self, scripts):
        server.run_once, self.calls = fake_run(scripts)
        return self.calls

    def test_draft_valid_converges(self):
        calls = self.patch({"otsl-drafter": [json.dumps(VALID)],
                            "otsl-corrector": []})
        out = server.extract_table(B64, "m")
        self.assertTrue(out["ok"])
        self.assertEqual(out["steps"], 1)
        self.assertEqual([c[0] for c in calls], ["otsl-drafter", "otsl-drafter"])

    def test_draft_invalid_then_correction_valid(self):
        calls = self.patch({"otsl-drafter": [json.dumps(INVALID_ROW_WIDTH),
                                             json.dumps(VALID)],
                            "otsl-corrector": [json.dumps(VALID)]})
        out = server.extract_table(B64, "m")
        self.assertTrue(out["ok"])
        self.assertEqual(out["steps"], 2)
        # the corrector's first turn must carry the validator errors
        self.assertIn("validator rejected", last_user(calls[1][1]))

    def test_repeated_reply_triggers_stricter_nudge(self):
        bad = json.dumps(INVALID_ROW_WIDTH)
        os.environ["OTSL_MAX_STEPS"] = "3"
        calls = self.patch({"otsl-drafter": [bad], "otsl-corrector": [bad]})
        out = server.extract_table(B64, "m")
        self.assertFalse(out["ok"])
        self.assertEqual(out["steps"], 4)      # draft + 3 rounds
        self.assertEqual(len(calls), 4)
        # round 2 gets the plain prompt; rounds 2+3 outputs repeat -> round 3+ nudged
        self.assertIn("validator rejected", last_user(calls[2][1]))
        self.assertIn("SAME invalid JSON", last_user(calls[3][1]))

    def test_changed_reply_uses_normal_correction_prompt(self):
        calls = self.patch({"otsl-drafter": [json.dumps(INVALID_ROW_WIDTH)],
                            "otsl-corrector": [json.dumps(INVALID_OTHER),
                                              json.dumps(INVALID_OTHER)]})
        out = server.extract_table(B64, "m")
        self.assertFalse(out["ok"])
        self.assertIn("validator rejected", last_user(calls[1][1]))
        self.assertNotIn("SAME invalid JSON", last_user(calls[1][1]))

    def test_unparseable_draft_gets_json_demand(self):
        calls = self.patch({"otsl-drafter": ["sorry, I cannot read this"],
                            "otsl-corrector": [json.dumps(VALID)]})
        out = server.extract_table(B64, "m")
        self.assertTrue(out["ok"])
        self.assertIn("not a JSON object", last_user(calls[1][1]))

    def test_stuck_repeat_breaks_early(self):
        """Greedy model repeating the same invalid reply: stop after the nudge
        round instead of burning the whole (20-round) budget."""
        os.environ["OTSL_MAX_STEPS"] = "10"
        bad = json.dumps(INVALID_ROW_WIDTH)
        calls = self.patch({"otsl-drafter": [bad], "otsl-corrector": [bad]})
        out = server.extract_table(B64, "m")
        self.assertFalse(out["ok"])
        self.assertEqual(len(calls), 4)   # draft + round1 + round2 (nudge) + round3 -> stuck
        self.assertEqual(out["steps"], 4)

    def test_correction_prompt_has_row0_merge_advice(self):
        p = server.correction_prompt(["R2 at row 0 col 0"])
        self.assertIn("ucel/xcel", p)
        self.assertIn("fcel ORIGIN", p)
        p2 = server.correction_prompt(["token xyz unknown"])
        self.assertNotIn("ucel/xcel", p2)

    def test_budget_respected(self):
        os.environ["OTSL_MAX_STEPS"] = "2"
        bad = json.dumps(INVALID_ROW_WIDTH)
        calls = self.patch({"otsl-drafter": [bad], "otsl-corrector": [bad]})
        out = server.extract_table(B64, "m")
        self.assertFalse(out["ok"])
        self.assertEqual(out["steps"], 3)      # draft + 2 rounds, no more
        self.assertEqual(len(calls), 3)


class AgentFactoryTests(unittest.TestCase):
    def test_drafter_has_no_tools(self):
        agent = server.make_drafter("m")(None)
        self.assertEqual(agent.name, "otsl-drafter")
        self.assertFalse(agent.tools)

    def test_corrector_has_validator_and_image_tools(self):
        import base64 as b64mod
        agent = server.make_corrector(b64mod.b64encode(b"x").decode(), "m")(None)
        self.assertEqual(agent.name, "otsl-corrector")
        self.assertEqual(sorted(t.name for t in agent.tools),
                         ["crop_region", "draw_grid", "validate_otsl", "zoom_region"])
        self.assertIn("draw_grid", agent.instructions)


if __name__ == "__main__":
    unittest.main(verbosity=2)