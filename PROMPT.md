# Harness prompt

One agent, one table crop: extract OTSL, self-validate with `otsl_rules.check`,
self-correct, stop on VALID or round 20. Replaces the SDK drafter/corrector split
and the function-tool wrappers — validation, crop/zoom and grid re-reads run as
plain harness tools (shell + PIL).

## Prompt

Fill `{image_path}` and `{out_path}`, feed to `opencode run`:

```text
Extract the table structure from the image at {image_path} as OTSL
(Optimized Table Tokenization, arXiv:2305.03393) and write the result as JSON to
{out_path}.

Format: {"cols": <int>, "rows": <int>, "cells": [{"token": <t>, "text": <str>}, ...]}
Tokens:
- fcel = cell with content starting a grid row
- ecel = empty cell in a row
- lcel = position covered by a horizontal merge (look left)
- ucel = position covered by a vertical merge (look up)
- xcel = 2-D merged span covering its whole area
- nl = end-of-row marker
Rules: list cells in reading order (left to right, top to bottom); every row =
exactly cols entries + one nl; row 0 has no ucel/xcel; col 0 has no lcel/xcel;
lcel left-neighbour in {lcel,fcel,ecel}; ucel up-neighbour in {ucel,fcel,ecel};
xcel left-neighbour in {xcel,ucel}, up-neighbour in {xcel,lcel}; fcel text
non-empty; ecel text is "". Transcribe every visible text verbatim, including
Hindi/Devanagari.

Steps:
1. Read the image. Determine the grid: count rows and columns, find merged cells.
   Trust the verified count, not your first guess.
2. Write the full OTSL JSON to {out_path}.
3. Validate:
   python3 -c "import json; from otsl_rules import check; e = check(json.load(open('{out_path}'))); print('VALID' if not e else chr(10).join(e))"
4. If errors: fix exactly the positions they name. For unclear regions, crop or
   zoom them with PIL and read again. To verify the grid, draw your candidate
   boundary lines on the image and read it again — confirm the row/col counts
   against the drawn lines.
5. Repeat 3-4 until VALID. Max 20 rounds; never stop on an invalid table.
6. Reply with ONLY the final JSON object. No prose, no markdown fences.
```