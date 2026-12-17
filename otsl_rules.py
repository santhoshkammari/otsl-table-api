"""OTSL syntax validation rules (arXiv:2305.03393, Lysak et al., ICDAR 2023).

A record's table is {"cols": int, "rows": int, "cells": [{"token", "text"}, ...]}.
cells is a row-major sequence in which every row is terminated by one nl entry.

Rules enforced (paper section 4.2):
  R1  left neighbour of lcel in {lcel, fcel, ecel}
  R2  up neighbour of ucel in {ucel, fcel, ecel}
  R3  left neighbour of xcel in {xcel, ucel}; up neighbour of xcel in {xcel, lcel}
  R4  first row contains no ucel/xcel
  R5  first column contains no lcel/xcel (ucel is allowed there)
  R6  rectangular: `rows` nl-terminated rows, each of exactly `cols` entries
  plus: token vocabulary, fcel carries text, ecel carries none.
"""

TOKENS = ("fcel", "ecel", "lcel", "ucel", "xcel", "nl")


def check(table):
    """Return a list of violation strings for one table dict (empty list = valid)."""
    cells = table.get("cells") or []
    cols, rows = table.get("cols"), table.get("rows")
    errs = []
    toks = [c.get("token") for c in cells]
    bad = sorted({t for t in toks if t not in TOKENS})
    if bad:
        errs.append("bad tokens: " + ", ".join(bad[:5]))
    if not isinstance(cols, int) or not isinstance(rows, int) or cols < 1 or rows < 1:
        return errs + ["cols/rows must be positive integers"]
    grid, cur = [], []
    for c in cells:
        if c.get("token") == "nl":
            grid.append(cur)
            cur = []
        else:
            cur.append(c.get("token"))
    if cur:
        grid.append(cur)
    if len(grid) != rows:
        errs.append("%d nl-terminated rows, expected %d" % (len(grid), rows))
    bad_rows = [(ri, len(r)) for ri, r in enumerate(grid) if len(r) != cols]
    if bad_rows:
        errs.append("; ".join("row %d has %d entries, expected %d" % (ri, w, cols)
                              for ri, w in bad_rows[:5]))
    if errs:
        return errs
    for c in cells:
        t, txt = c.get("token"), (c.get("text") or "")
        if t == "fcel" and not txt.strip():
            errs.append("fcel with empty text")
        if t == "ecel" and txt.strip():
            errs.append("ecel with non-empty text")
    for ri, row in enumerate(grid):
        for ci, t in enumerate(row):
            if t == "lcel" and (ci == 0 or row[ci - 1] not in ("lcel", "fcel", "ecel")):
                errs.append("R1 at row %d col %d" % (ri, ci))
            elif t == "ucel" and (ri == 0 or grid[ri - 1][ci] not in ("ucel", "fcel", "ecel")):
                errs.append("R2 at row %d col %d" % (ri, ci))
            elif t == "xcel":
                if ci == 0 or row[ci - 1] not in ("xcel", "ucel"):
                    errs.append("R3-left at row %d col %d" % (ri, ci))
                if ri == 0 or grid[ri - 1][ci] not in ("xcel", "lcel"):
                    errs.append("R3-up at row %d col %d" % (ri, ci))
            elif t in ("ucel", "xcel") and ri == 0:
                errs.append("R4 at row %d col %d" % (ri, ci))
            elif t in ("lcel", "xcel") and ci == 0:
                errs.append("R5 at row %d col %d" % (ri, ci))
    return errs