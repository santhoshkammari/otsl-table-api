#!/usr/bin/env python3
"""OpenCode-harness OTSL table extraction.

Two agents, one Python loop, driven by the OpenCode session API (Self/opencode.py):

    drafter  one shot: image -> draft OTSL JSON written to {out}.
    fixer    loops: draws grid lines on the image, crops/zooms to read text,
             fixes the JSON, until otsl_rules.check says VALID. Max 20 rounds.

The fixer agent does the *seeing* (draw + crop + re-read); Python only runs the
deterministic gate between rounds and re-prompts with the exact errors. No SDK,
no function-tool wrappers — the harness bash/read/write tools do the work.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# opencode.py lives in the workspace Self skill; the gate lives in this repo.
SELF = Path.home() / "Master/Projects/workspace/AgentSkills/skills/agents/opencode/Self"
REPO = Path(__file__).resolve().parent
for p in (str(SELF), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

from opencode import Session                      # noqa: E402
from otsl_rules import check as otsl_check        # noqa: E402

# ---------------------------------------------------------------- agents

DRAFTER = """This image is a crop of one table from an Indian tender/PQC document.
Output the table structure as OTSL (arXiv:2305.03393) and write the result as JSON to
{out}. Reply with ONLY the JSON object.

Format: {{"cols": <int>, "rows": <int>, "cells": [{{"token": <t>, "text": <str>}}, ...]}}
Tokens: fcel = cell with content starting a grid row; ecel = empty cell in a row;
lcel = position covered by a horizontal merge (look left); ucel = position covered by
a vertical merge (look up); xcel = 2-D merged span; nl = end-of-row marker.
Every row = exactly cols entries + one nl. Reading order, left to right, top to bottom.
Transcribe every visible text verbatim, including Hindi/Devanagari. No prose, no fence."""

FIXER = """You are fixing the OTSL draft at {out} for the image at {image}.
You do NOT trust your first read. You verify by LOOKING at the image — drawing lines on
it and cropping it — until the validator says VALID. This is fix round {round}.
Never stop on an invalid table.

The validator just reported these errors:
{errors}

Each round, in this order:

1. SEE THE TEXT — crop the named regions with PIL and look at them; zoom (resize up) for
   small or degraded text. Transcribe verbatim, incl. Hindi/Devanagari. Do not guess a
   cell you have not looked at.

2. VERIFY THE GRID BY DRAWING — draw your candidate row/column boundary lines on the image
   (PIL ImageDraw; e.g. red = row lines, blue = col lines), save it, and LOOK at the drawn
   image. Shift coordinates until every line sits exactly on a real border, then count the
   rows and columns off the drawn lines. Trust THAT verified count, not your first guess.

3. FIX THE JSON — correct only what you saw and what the errors name: grid count vs the
   drawn lines; merges (row 0 and col 0 are never lcel/ucel/xcel; a vertically-merged
   section label is an fcel ORIGIN carrying the text with ucel below it — NOT a repeated
   fcel); cell text vs what you read in the crop. Write the corrected JSON to {out}.

4. VALIDATE — run:
   python3 -c "import json; from otsl_rules import check; e = check(json.load(open('{out}'))); print('VALID' if not e else chr(10).join(e))"
   Fix every error it names, at the exact position it names.

When the validator prints VALID, reply with ONLY the final JSON object. No prose, no fence."""

# ---------------------------------------------------------------- loop

def gate(out_path: Path) -> list[str]:
    """Deterministic check; a list of error strings, empty when VALID."""
    try:
        return otsl_check(json.loads(out_path.read_text()))
    except Exception as exc:                       # missing file, bad JSON, bad shape
        return [f"unreadable: {exc}"]


def extract(image: str, out: str, *, server: str, model: str, directory: str,
            max_rounds: int = 20) -> bool:
    """Draft once, then fix until VALID. Returns True when the table is valid."""
    out_path = Path(out)
    session = Session(server=server, directory=directory, model=model,
                      title=f"otsl {Path(image).name}")

    session.ask(DRAFTER.format(image=image, out=out))

    for rnd in range(1, max_rounds + 1):
        errors = gate(out_path)
        if not errors:
            print(f"VALID after {rnd - 1} fix round(s)")
            return True
        print(f"round {rnd}: {len(errors)} error(s) -> fixing")
        session.ask(FIXER.format(image=image, out=out, round=rnd,
                                 errors="\n".join(f"- {e}" for e in errors)))

    return not gate(out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenCode-harness OTSL extraction")
    ap.add_argument("image", help="path to the table crop image")
    ap.add_argument("out", help="path to write the OTSL JSON")
    # Session runs LOCALLY (local image/out/gate/PIL); only inference goes to gpu4
    # via the "gpu4" provider. server=None -> the local OpenCode server.
    ap.add_argument("--server", default=None, help="OpenCode server (default: local)")
    ap.add_argument("--model", default="gpu4/Qwen4-35B-A3B")
    ap.add_argument("--directory", default=str(REPO))
    ap.add_argument("--rounds", type=int, default=20)
    args = ap.parse_args()

    ok = extract(args.image, args.out, server=args.server, model=args.model,
                 directory=args.directory, max_rounds=args.rounds)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())