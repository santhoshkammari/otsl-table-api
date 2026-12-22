#!/usr/bin/env python3
"""OpenCode-harness OTSL table extraction — four agents, one Python loop.

    drafter       one shot: image -> draft OTSL JSON at {out}
    grid_checker  draws boundary lines on the image, verifies rows/cols/merges -> bugs or NONE
    bug_collector crops/zooms, reads text, verifies every cell -> bugs or NONE
    fixer         applies the reported bugs -> corrected JSON

Python drives the loop and runs only a basic sanity gate; correctness is judged by the
two verifier agents (otsl_rules.check is a cheap shape pre-filter, never the stop signal).
Stop when BOTH verifiers report no bugs. Max 20 rounds.

The session runs locally (image, out, tools/, otsl_rules.py on one filesystem); only
inference goes to gpu4 via the "gpu4" provider. Drawing/cropping use tools/draw_grid.py
and tools/crop.py through the harness bash tool — no SDK, no function-tool wrappers.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SELF = Path.home() / "Master/Projects/workspace/AgentSkills/skills/agents/opencode/Self"
REPO = Path(__file__).resolve().parent
for p in (str(SELF), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from opencode import Session                    # noqa: E402

MODEL = "gpu4/Qwen4-35B-A3B"
MAX_ROUNDS = 20
TURN_TIMEOUT = 900

# ---------------------------------------------------------------- agents

DRAFTER = """This image is a crop of one table from an Indian tender/PQC document.
Output the table structure as OTSL (arXiv:2305.03393).

Format: {"cols": <int>, "rows": <int>, "cells": [{"token": <t>, "text": <str>}, ...]}
Tokens: fcel = cell with content starting a grid row; ecel = empty cell in a row;
lcel = position covered by a horizontal merge (look left); ucel = position covered by a
vertical merge (look up); xcel = 2-D merged span; nl = end-of-row marker. Every row =
exactly cols entries + one nl. Reading order, left to right, top to bottom. Transcribe
every visible text verbatim, including Hindi/Devanagari.

Write the JSON to __OUT__ and reply with ONLY the JSON object. No prose, no fence."""

GRID_CHECKER = """You are the GRID checker. Image: __IMAGE__. Draft OTSL: __OUT__. Round __ROUND__.
Verify the grid by DRAWING, not by trusting the draft.

1. Look at the image. Propose pixel coordinates for candidate row and column boundary lines.
2. Draw them:  python3 tools/draw_grid.py __IMAGE__ "<y1,y2,...>" "<x1,x2,...>" /tmp/grid.png
   (red = horizontal row lines, blue = vertical col lines). Then READ /tmp/grid.png and look.
3. Adjust the coordinates until every line sits exactly on a real border. Count the rows and
   columns off the drawn lines.
4. Compare with the draft's cols/rows/cells. Also check merges: row 0 and col 0 are never
   lcel/ucel/xcel; a vertically merged label is an fcel origin with ucel below it.

Report ONLY the grid bugs you can see, as a JSON array of strings, e.g.
["row count is 8 not 9", "col 0 row 3 should be ucel not fcel"].
If the grid is fully correct, reply NONE. No prose — only the array or NONE."""

BUG_COLLECTOR = """You are the CONTENT checker. Image: __IMAGE__. Draft OTSL: __OUT__. Round __ROUND__.
Verify every cell by CROPPING and ZOOMING — not by trusting the draft.

1. Look at the image. For each region, crop/zoom to read the text:
   python3 tools/crop.py __IMAGE__ <x> <y> <w> <h> /tmp/crop.png <scale>
   Then READ /tmp/crop.png. Transcribe verbatim, incl. Hindi/Devanagari. Do not guess a cell
   you have not looked at.
2. Compare each cell's text and token (fcel/ecel/lcel/ucel/xcel) with the draft.
3. Check merges make sense (lcel looks left, ucel looks up, xcel spans).

Report ONLY the content bugs you can see, as a JSON array of strings, e.g.
["cell (2,1) text should be 'Total' not 'Totals'", "row 5 col 2 is empty -> ecel not fcel"].
If every cell is correct, reply NONE. No prose — only the array or NONE."""

FIXER = """You are fixing the OTSL draft at __OUT__ for the image at __IMAGE__. Round __ROUND__.
The verifiers reported these bugs:
__ERRORS__

For each bug: look at the relevant part of the image (crop/zoom for text, draw lines for the
grid), confirm it, then fix the draft. Do not change cells the bugs do not name unless you
can see they are wrong.

Write the corrected JSON to __OUT__, then run:
  python3 -c "import json; from otsl_rules import check; e = check(json.load(open('__OUT__'))); print('VALID' if not e else chr(10).join(e))"
Fix any rule errors it reports (a basic shape check, not the correctness verdict).

Reply with ONLY the final JSON object. No prose, no fence."""

# ---------------------------------------------------------------- helpers

def fill(tmpl: str, **kw) -> str:
    for k, v in kw.items():
        tmpl = tmpl.replace("__" + k.upper() + "__", str(v))
    return tmpl


def sanity(out_path: Path) -> list[str]:
    """Basic shape gate only — never the correctness verdict."""
    try:
        t = json.loads(out_path.read_text())
    except Exception as exc:
        return [f"not valid JSON: {exc}"]
    if not isinstance(t, dict):
        return ["top level is not a JSON object"]
    probs = [f"missing '{k}'" for k in ("cols", "rows", "cells") if k not in t]
    if "cells" in t and not isinstance(t["cells"], list):
        probs.append("cells is not a list")
    return probs


def parse_report(reply: str | None) -> list[str]:
    """Verifier reply -> list of bug strings; empty when it said NONE/done."""
    t = (reply or "").strip()
    if not t:
        return []
    t = re.sub(r"^```[a-z]*\s*|\s*```$", "", t).strip()
    try:
        arr = json.loads(t)
        if isinstance(arr, list):
            return [str(x) for x in arr if str(x).strip()]
    except Exception:
        pass
    low = t.lower()
    if (low in ("none", "done", "[]") or "no bugs" in low or "no issues" in low
            or "all correct" in low or "fully correct" in low):
        return []
    return [t[:500]]

# ---------------------------------------------------------------- loop

def extract(image: str, out: str, *, server: str | None = None, model: str = MODEL,
            directory: str | None = None, max_rounds: int = MAX_ROUNDS,
            verbose: bool = True) -> tuple[bool, int]:
    """Draft once, then verify+fix until both verifiers report no bugs.

    Returns (converged, rounds). The JSON is always written to `out`.
    """
    out_path = Path(out)
    directory = directory or str(REPO)
    s = Session(server=server, directory=directory, model=model,
               title=f"otsl {Path(image).name}")

    s.ask(fill(DRAFTER, out=out))

    rounds = 0
    for rnd in range(1, max_rounds + 1):
        rounds = rnd
        probs = sanity(out_path)
        if probs:
            if verbose:
                print(f"round {rnd}: sanity {probs} -> fixing", flush=True)
            s.ask(fill(FIXER, image=image, out=out, round=rnd,
                      errors="\n".join("- sanity: " + p for p in probs)),
                  timeout=TURN_TIMEOUT)
            continue

        grid = parse_report(s.ask(fill(GRID_CHECKER, image=image, out=out, round=rnd),
                                  timeout=TURN_TIMEOUT))
        bugs = parse_report(s.ask(fill(BUG_COLLECTOR, image=image, out=out, round=rnd),
                                  timeout=TURN_TIMEOUT))
        if verbose:
            print(f"round {rnd}: grid_bugs={len(grid)} content_bugs={len(bugs)}", flush=True)
        if not grid and not bugs:
            return True, rounds

        s.ask(fill(FIXER, image=image, out=out, round=rnd,
                  errors="\n".join("- " + b for b in grid + bugs)),
              timeout=TURN_TIMEOUT)

    return False, rounds


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCode-harness OTSL extraction")
    ap.add_argument("image", help="path to the table crop image")
    ap.add_argument("out", help="path to write the OTSL JSON")
    ap.add_argument("--server", default=None, help="OpenCode server (default: local)")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--directory", default=str(REPO))
    ap.add_argument("--rounds", type=int, default=MAX_ROUNDS)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    ok, rounds = extract(args.image, args.out, server=args.server, model=args.model,
                        directory=args.directory, max_rounds=args.rounds,
                        verbose=not args.quiet)
    print(("CONVERGED" if ok else "NOT CONVERGED"), f"after {rounds} round(s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())