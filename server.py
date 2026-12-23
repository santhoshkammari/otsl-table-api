#!/usr/bin/env python3
"""Agentic OTSL table-structure extraction service (FastAPI).

POST /agentic-table-extraction accepts a table crop (base64 string, file path, or
raw image bytes) and returns its structure as OTSL (arXiv:2305.03393). The agent
runs on the OpenAI Agents SDK (Agent/Runner/function_tool) against any
OpenAI-compatible chat endpoint (vLLM, TGI, ...): a tool-free draft, then a
corrector agent with tools (validate_otsl, crop_region, zoom_region) that fixes
validator errors until the table validates, then a visual re-examination pass.

Interactive API docs: http://host:port/docs (FastAPI auto-generated).

Environment configuration (nothing is hardcoded; all of it is input-time changeable):
  OTSL_BASE_URL    required  OpenAI-compatible base URL, e.g. https://host/v1
  OTSL_API_KEY    optional  bearer token sent to the chat endpoint
  OTSL_MODEL_ID   optional  model id; when unset it is auto-detected from {base}/models
  OTSL_MAX_STEPS  optional  outer correction rounds, default 20; the loop stops
                    early on a valid table or when the model repeats the same
                    invalid reply (greedy models cannot recover by retrying)
  OTSL_MAX_TURNS  optional  agent turns (tool iterations) per round, default 20
  OTSL_MAX_TOKENS optional  per-call completion cap, default 16384
  OTSL_TEMPERATURE optional  sampling temperature, default 0 (greedy)
  OTSL_THINKING   optional  "1" asks the server for reasoning tokens, default "0"
  OTSL_HOST       optional  listen address, default 0.0.0.0
  OTSL_PORT       optional  listen port, default 8097
  OTSL_OUTPUT     optional  default output style: markdown (default — the pipe
                    table; JSON error body when no valid table), json,
                    html (rendered page: image + drawn table), or all
  OTSL_LOG_LEVEL  optional  DEBUG for full agent-loop traces (image bytes,
                    draft summaries, validator errors, per-step decisions),
                    default INFO (one line per request)
A request may also override the model per call with {"model": "<id>"} and the
output style with {"output": "..."}, ?output=..., or a multipart "output" part.
Browsers sending Accept: text/html get the rendered page automatically.

Dependencies: fastapi, uvicorn (pip install -r requirements.txt).
"""
import asyncio
import base64
import json
import logging
import os
import pathlib
import re
import sys
import time
import urllib.request

import uvicorn
from agents import (Agent, ModelSettings, OpenAIChatCompletionsModel, Runner,
                    function_tool, set_tracing_disabled)
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.openapi.utils import get_openapi
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from typing import List, Optional

import otsl_render
from otsl_rules import check as validate_table

SYSTEM = """You are a table-structure recognition agent. Output OTSL (arXiv:2305.03393):
{"cols": int, "rows": int, "cells": [{"token": t, "text": "..."}]}; t in
{fcel, ecel, lcel, ucel, xcel}; fcel=content cell, ecel=empty, lcel=covered by horizontal
merge, ucel=covered by vertical merge, xcel=2-D span; each row terminated by one nl entry.
Rules: row 0 no ucel/xcel; col 0 no lcel/xcel (ucel allowed); lcel left-neighbour in
{lcel,fcel,ecel}; ucel up-neighbour in {ucel,fcel,ecel}; xcel left-neighbour in
{xcel,ucel}, up-neighbour in {xcel,lcel}; fcel text non-empty, ecel text "".
WORKFLOW: call validate_otsl on your draft, fix the errors it reports, call it again; only
when it reports valid, reply with ONLY the final JSON object (no prose, no fences)."""

DRAFT_PROMPT = """This image is a crop of one table from an Indian tender/PQC document. Output the table structure as OTSL (Optimized Table Tokenization, arXiv:2305.03393). Reply with ONLY a JSON object:
{"cols": <grid column count>, "rows": <grid row count>, "cells": [{"token": "fcel|ecel|lcel|ucel|xcel|nl", "text": "<cell content, empty string if none>"}]}
Tokens: fcel = cell with content starting a grid row; ecel = empty cell in a row; lcel = position covered by a horizontal merge (look left); ucel = position covered by a vertical merge (look up); xcel = 2-D merged span covering its whole area; nl = end-of-row marker. List cells in reading order (left to right, top to bottom): every row lists exactly cols entries — one per grid position, merged positions included as lcel/ucel/xcel — followed by exactly one {"token": "nl", "text": ""} entry. Transcribe every visible text verbatim, including Hindi/Devanagari. No prose, no markdown fence."""


def env(name, default=None):
    return os.environ.get(name, default)


log = logging.getLogger("otsl")
if not log.handlers:
    _h = logging.StreamHandler(sys.stderr)
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s otsl | %(message)s",
                                      "%Y-%m-%d %H:%M:%S"))
    log.addHandler(_h)
log.setLevel(getattr(logging, (env("OTSL_LOG_LEVEL") or "INFO").upper(), logging.INFO))


def brief(obj, limit=300):
    """One-line, length-capped preview for logs."""
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)
    s = (s or "").replace("\n", " ")
    return s if len(s) <= limit else s[:limit] + "...(%d chars)" % len(s)


def grid_summary(t):
    if not t:
        return "None"
    return "%sx%s grid, %d cell entries" % (t.get("cols"), t.get("rows"),
                                            len(t.get("cells") or []))



def resolve_model(requested=None):
    if requested:
        return requested
    fixed = env("OTSL_MODEL_ID")
    if fixed:
        return fixed
    req = urllib.request.Request(env("OTSL_BASE_URL", "").rstrip("/") + "/models")
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)["data"]
    if not data:
        raise RuntimeError("chat endpoint exposes no models")
    return data[0]["id"]


set_tracing_disabled(True)


def sdk_client():
    return AsyncOpenAI(base_url=env("OTSL_BASE_URL", ""),
                      api_key=env("OTSL_API_KEY") or "unused")


def model_settings():
    return ModelSettings(
        temperature=float(env("OTSL_TEMPERATURE", "0")),
        max_tokens=int(env("OTSL_MAX_TOKENS", "16384")),
        extra_body={"chat_template_kwargs":
                    {"enable_thinking": env("OTSL_THINKING", "0") == "1"}})


def image_items(image_b64, text):
    """SDK input items: one image + one instruction, as the first user turn."""
    return [{"role": "user", "content": [
        {"type": "input_image",
         "image_url": "data:image/jpeg;base64," + image_b64},
        {"type": "input_text", "text": text}]}]


def run_once(build_agent, items, max_turns):
    """One SDK agent session with a fresh client; returns (final_text, history)."""
    client = sdk_client()
    agent = build_agent(client)
    log.debug("agent %s: run (max_turns=%d, items=%d)", agent.name, max_turns, len(items))

    async def _run():
        try:
            res = await Runner.run(agent, items, max_turns=max_turns)
            return res.final_output, res.to_input_list()
        finally:
            await client.close()
    text, history = asyncio.run(_run())
    log.debug("agent %s: done -> %s", agent.name, brief(text))
    return text, history


def make_drafter(model_name):
    """Phase 1/3 agent: reads the image, no tools (tools induce empty placeholder
    calls on this model family — benchmarked)."""
    def build(client):
        return Agent(name="otsl-drafter", instructions=SYSTEM,
                    model=OpenAIChatCompletionsModel(openai_client=client,
                                                    model=model_name),
                    model_settings=model_settings())
    return build


CORRECTOR_SYSTEM = """You are fixing an invalid OTSL table draft for the same image.
Work like a careful human inspector, in this order:

1. INSPECT — use crop_region(x,y,w,h) / zoom_region(x,y,w,h) to read sections of
   the image; zoom for small or degraded text. Transcribe text verbatim.
2. VERIFY THE GRID — propose candidate boundary coordinates and call
   draw_grid(y_lines, x_lines) (red = horizontal row boundaries, blue = vertical
   column boundaries; comma-separated pixel coordinates). It reports the real
   row/column count and any lines that miss a border. Adjust coordinates and
   call again until every line sits on a real border; trust THAT verified count,
   not your first guess.
3. MERGES — vertically merged section labels (e.g. DESIGN / MOC in a first
   column) are fcel ORIGINS carrying the visible text, with ucel below them;
   row 0 and column 0 can never be covered tokens (lcel/ucel/xcel).
4. VALIDATE — call validate_otsl(json_str) on your full candidate, fix every
   reported error, and repeat until it reports valid.
5. ANSWER — reply with ONLY the final JSON object (no prose, no fences).

Tools: validate_otsl, crop_region, zoom_region, draw_grid."""

REEXAM_PROMPT = ("Re-examine the image against this draft: check the grid count, every "
                "merge and every cell text verbatim (incl. Devanagari). If the draft is "
                "wrong anywhere, reply with ONLY the corrected JSON object; if fully "
                "correct, reply with ONLY the same JSON object.")


def make_corrector(image_b64, model_name):
    """Phase 2 agent factory: SDK Agent with validate_otsl + crop/zoom tools."""
    raw = base64.b64decode(image_b64)

    def _region(x, y, w, h, scale):
        import io
        from PIL import Image
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        box = (max(0, int(x)), max(0, int(y)),
               min(im.width, int(x) + int(w)), min(im.height, int(y) + int(h)))
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        crop = im.crop(box)
        if scale > 1:
            crop = crop.resize((crop.width * scale, crop.height * scale), Image.LANCZOS)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode()

    def _annotate(y_lines, x_lines):
        import io
        from PIL import Image, ImageDraw
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        d = ImageDraw.Draw(im)

        def parse(s):
            out = []
            for part in str(s or "").replace(";", ",").split(","):
                part = part.strip()
                if part.lstrip("-").isdigit():
                    out.append(int(part))
            return out
        ys = sorted(v for v in parse(y_lines) if 0 <= v < im.height)
        xs = sorted(v for v in parse(x_lines) if 0 <= v < im.width)
        for y in ys:
            d.line([(0, y), (im.width - 1, y)], fill=(255, 0, 0), width=2)
        for x in xs:
            d.line([(x, 0), (x, im.height - 1)], fill=(0, 0, 255), width=2)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return base64.b64encode(buf.getvalue()).decode(), len(ys), len(xs)

    async def _ask(client, b64, text, max_tokens=1024):
        msg = await client.chat.completions.create(
            model=model_name, max_tokens=max_tokens, temperature=0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": [
                {"type": "image_url",
                 "image_url": {"url": "data:image/jpeg;base64," + b64}},
                {"type": "text", "text": text}]}])
        return msg.choices[0].message.content or "(no response)"

    async def _transcribe(client, x, y, w, h, scale):
        b64 = await asyncio.to_thread(_region, x, y, w, h, scale)
        if not b64:
            return "region out of bounds"
        return await _ask(
            client, b64,
            "Transcribe this table fragment: every row on one line, cells "
            "separated by ' | ', empty cells as ''. Reading order only.", 2048)

    def build(client):
        @function_tool
        async def validate_otsl(json_str: str) -> str:
            """Check an OTSL table JSON (passed as a string) against the syntax
            rules; returns {valid, errors}."""
            try:
                cand = json.loads(json_str)
            except ValueError:
                return json.dumps({"valid": False,
                                  "errors": ["tool argument is not valid JSON"]})
            errs = validate_table(cand) if cand else ["empty draft"]
            return json.dumps({"valid": not errs, "errors": errs}, ensure_ascii=False)

        @function_tool
        async def crop_region(x: int, y: int, w: int, h: int) -> str:
            """Transcribe a pixel region (x, y, width, height) of the table image."""
            return await _transcribe(client, x, y, w, h, 1)

        @function_tool
        async def zoom_region(x: int, y: int, w: int, h: int) -> str:
            """Transcribe a pixel region at 2x magnification (small/degraded text)."""
            return await _transcribe(client, x, y, w, h, 2)

        @function_tool
        async def draw_grid(y_lines: str, x_lines: str) -> str:
            """Draw candidate table-boundary lines on the image (red = row
            boundaries, blue = column boundaries; comma-separated pixel coords)
            and verify they align with the real cell borders. Returns the real
            row/column count and any misplaced lines."""
            b64, ny, nx = await asyncio.to_thread(_annotate, y_lines, x_lines)
            if not ny and not nx:
                return "no valid coordinates parsed; pass comma-separated pixel values"
            return await _ask(
                client, b64,
                "This table image has candidate boundary lines drawn on it: "
                f"{ny} RED horizontal lines and {nx} BLUE vertical lines. Answer "
                "briefly: (1) how many rows and columns does the REAL grid have? "
                "(2) list any drawn lines that miss a real border or duplicate "
                "one, and where to move or add them.")

        return Agent(name="otsl-corrector", instructions=CORRECTOR_SYSTEM,
                     model=OpenAIChatCompletionsModel(openai_client=client,
                                                     model=model_name),
                     tools=[validate_otsl, crop_region, zoom_region, draw_grid],
                     model_settings=model_settings())
    return build


def extract_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return repair_json(m.group(0))


def repair_json(text):
    """Salvage truncated JSON: cut back to the last complete '}' and close open
    containers. Returns parsed object or None."""
    if not text:
        return None
    try:
        return json.loads(text)
    except ValueError:
        pass
    pos = text.rfind("}")
    tries = 0
    while pos > 0 and tries < 5:
        tries += 1
        candidate = text[:pos + 1]
        stack, in_str, esc = [], False, False
        for ch in candidate:
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append(ch)
            elif ch in "}]" and stack:
                stack.pop()
        closers = "".join("}" if c == "{" else "]" for c in reversed(stack))
        try:
            return json.loads(candidate + closers)
        except ValueError:
            pos = text.rfind("}", 0, pos)
    return None


def finalize(drafter, image_b64, draft, steps):
    """Phase 3: visual re-examination by the drafter agent, then the response."""
    log.debug("phase 3: re-examining image against draft %s", grid_summary(draft))
    items = image_items(image_b64, "Draft OTSL: " + json.dumps(draft, ensure_ascii=False))
    items += [{"role": "assistant", "content": json.dumps(draft, ensure_ascii=False)},
              {"role": "user", "content": REEXAM_PROMPT}]
    text, _ = run_once(drafter, items, 1)
    checked = extract_json(text)
    if checked and not validate_table(checked):
        draft = checked
        log.debug("phase 3: re-examination replaced the draft (%s)", grid_summary(draft))
    else:
        log.debug("phase 3: re-examination kept the draft")
    return {"ok": True, "table": draft, "steps": steps, "errors": []}


def correction_prompt(errs):
    """Error-class-aware correction instruction."""
    joined = "; ".join(errs[:8])
    structural = any("entries" in e or "rows" in e for e in errs)
    if structural:
        base = ("The validator rejected the draft on grid structure: " + joined +
                ". Re-count the rows and columns from the image (every horizontal band is "
                "one row; every vertical strip one column), then output the complete "
                "corrected JSON object. Call validate_otsl on your fix; when it reports "
                "valid, reply with ONLY the corrected JSON object.")
    else:
        base = ("The validator rejected the draft: " + joined +
                ". Fix the reported positions against the image, call validate_otsl on "
                "your fix; when it reports valid, reply with ONLY the corrected JSON "
                "object.")
    if any("row 0" in e for e in errs):
        base += (" Remember: row 0 can never contain ucel/xcel — a merge that starts "
                 "at the top has an fcel ORIGIN holding the visible label text "
                 "(section labels like DESIGN/MOC in a first column are fcel origins "
                 "with ucel below them). Check the first column for vertically merged "
                 "section labels and transcribe each origin's text.")
    return base


def extract_table(image_b64, model):
    max_rounds = int(env("OTSL_MAX_STEPS", "20"))
    max_turns = int(env("OTSL_MAX_TURNS", "20"))
    drafter = make_drafter(model)
    log.debug("loop start: model=%s rounds<=%d turns/round<=%d, image ~%d bytes",
              model, max_rounds, max_turns, len(image_b64) * 3 // 4)
    # Phase 1: single tool-free draft (tools induce empty placeholder calls here)
    draft_text, _ = run_once(drafter, image_items(image_b64, DRAFT_PROMPT), 1)
    draft = extract_json(draft_text)
    log.debug("phase 1: draft %s", grid_summary(draft) if draft else "unparseable")
    steps = 1
    if draft is not None:
        errs = validate_table(draft)
        if not errs:
            log.debug("loop: draft VALID -> finalize")
            return finalize(drafter, image_b64, draft, steps)
        log.debug("loop: draft INVALID: %s", "; ".join(errs[:8]))
        items = image_items(image_b64, "Draft OTSL: " + json.dumps(draft, ensure_ascii=False))
        items += [{"role": "assistant", "content": json.dumps(draft, ensure_ascii=False)},
                  {"role": "user", "content": correction_prompt(errs)}]
    else:
        items = image_items(image_b64,
                            "Your previous reply was not a JSON object. Extract this table "
                            "as OTSL (rules in your instructions). Validate your fix with "
                            "validate_otsl, then reply with ONLY the final JSON object.")
    # Phase 2: SDK agent with tools; each round is one Runner.run session, the
    # validator errors (or the repeat-nudge) go back in as the next user turn.
    corrector = make_corrector(image_b64, model)
    last, prev_dump, repeats, used = draft, None, 0, 0
    for rnd in range(1, max_rounds + 1):
        used = rnd
        log.debug("loop: correction round %d/%d", rnd, max_rounds)
        text, items = run_once(corrector, items, max_turns)
        cand = extract_json(text)
        if cand:
            last = cand
            errs = validate_table(cand)
            dump = json.dumps(cand, sort_keys=True)
            log.debug("loop: round %d reply %s", rnd,
                      "VALID -> finalize" if not errs else "INVALID: " + "; ".join(errs[:5]))
            if not errs:
                return finalize(drafter, image_b64, cand, steps + rnd)
            if dump == prev_dump:
                repeats += 1
                if repeats >= 2:
                    log.debug("loop: STUCK — same invalid reply %d times in a row "
                              "(greedy model, further rounds are futile); stopping", repeats)
                    break
                log.debug("loop: round %d repeated the previous reply verbatim; "
                          "sending a stricter nudge", rnd)
                items.append({"role": "user", "content":
                    "You sent the SAME invalid JSON again. Stop re-sending it. "
                    "Concrete errors to fix: " + "; ".join(errs[:5]) +
                    ". Re-read the image row by row (every horizontal line of the "
                    "table is one row), use crop_region/zoom_region on unclear "
                    "areas, and output a DIFFERENT, corrected JSON object."})
            else:
                repeats = 0
                items.append({"role": "user", "content": correction_prompt(errs)})
            prev_dump = dump
        else:
            log.debug("loop: round %d reply had no JSON object", rnd)
            repeats = 0
            items.append({"role": "user",
                          "content": "No JSON found. Reply with ONLY the OTSL JSON object."})
    errs = (validate_table(last) if last
            else ["no valid OTSL output in %d rounds" % max_rounds])
    log.debug("loop: EXHAUSTED (%d rounds), best-effort %s, errors: %s",
              used, grid_summary(last), "; ".join(errs[:5]))
    return {"ok": False, "table": last, "steps": steps + used, "errors": errs}


def load_image(body, content_type):
    """Return (base64, model_override, source_label) or (None, error, None)."""
    if content_type and content_type.startswith("image/"):
        return base64.b64encode(body).decode(), None, "bytes"
    try:
        payload = json.loads(body or b"{}")
    except ValueError:
        return None, "body is neither image bytes nor a JSON object", None
    image = payload.get("image")
    if not image:
        return None, "missing 'image' (base64 string or file path)", None
    if len(image) <= 4096:
        try:
            if pathlib.Path(image).exists():
                return base64.b64encode(pathlib.Path(image).read_bytes()).decode(), \
                    payload.get("model"), "path"
        except OSError:
            pass
    try:
        base64.b64decode(image, validate=True)
        return image, payload.get("model"), "base64"
    except Exception:
        return None, "not a base64 string nor an existing path", None


STYLES = ("json", "markdown", "html", "all")


def render_page(image_b64, out, elapsed_ms):
    """Self-contained HTML result page: original image + drawn table + markdown + JSON."""
    import html as _h
    table = out["table"] or {}
    parts = ['<!DOCTYPE html><html><head><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>otsl-table-api — result</title></head>',
             '<body style="font:14px sans-serif;margin:24px;color:#24292f">',
             '<p><a href="/">&larr; new extraction</a> &middot; <a href="/docs">API docs</a>',
             '</p>']
    if out["ok"]:
        parts.append('<p style="color:#1a7f37"><b>ok</b> &middot; %s x %s grid &middot; '
                     '%d steps &middot; %d ms</p>'
                     % (table.get("cols"), table.get("rows"), out["steps"], elapsed_ms))
    else:
        parts.append('<p style="color:#cf222e"><b>not converged (422)</b> &middot; '
                     'best-effort draft below &middot; errors: %s</p>'
                     % _h.escape("; ".join(out["errors"][:5])))
    if image_b64:
        parts.append('<h3>Original image</h3><img style="max-width:100%%" '
                     'src="data:image/jpeg;base64,%s">' % image_b64)
    if table.get("cells"):
        parts.append('<h3>Extracted table (drawn)</h3>%s' % otsl_render.render_html(table))
        parts.append('<h3>Markdown</h3><pre style="background:#f6f8fa;padding:8px;'
                     'overflow:auto">%s</pre>' % _h.escape(otsl_render.render_markdown(table)))
        parts.append('<details><summary>OTSL JSON</summary><pre style="background:#f6f8fa;'
                     'padding:8px;overflow:auto">%s</pre></details>'
                     % _h.escape(json.dumps(table, ensure_ascii=False, indent=1)))
    parts.append('</body></html>')
    return "".join(parts)


LANDING_HTML = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>otsl-table-api</title></head>
<body style="font:14px sans-serif;margin:24px;color:#24292f;max-width:720px">
<h2>otsl-table-api</h2>
<p>Upload a table crop (or paste a path / base64 string); get its structure back as
OTSL (arXiv:2305.03393) — drawn table, markdown, and JSON.</p>
<form action="/agentic-table-extraction" method="post" enctype="multipart/form-data">
  <p><input type="file" name="file" accept="image/*"></p>
  <p>or paste a path / base64:<br>
     <input type="text" name="image" size="60" style="width:100%"
            placeholder="/abs/path/table.jpeg  or  base64 string"></p>
  <p>Output: <select name="output">
     <option value="markdown" selected>markdown</option>
     <option value="json">json</option>
     <option value="html">html (drawn table)</option>
     <option value="all">all</option></select></p>
  <p><button type="submit">Extract</button></p>
</form>
<p><a href="/docs">Swagger UI</a> &middot; <a href="/health">health</a></p>
</body></html>"""


def handle_extraction(body, content_type, style, output_override=None):
    log.debug("request: content_type=%s body=%d bytes style=%s", content_type,
              len(body or b""), style)
    image_b64, model_override, source = load_image(body, content_type)
    if image_b64 is None:
        log.warning("request rejected (400): %s", model_override)
        return JSONResponse(status_code=400, content={"ok": False, "error": model_override})
    if output_override:
        style = output_override
    if style not in STYLES:
        return JSONResponse(status_code=400,
                           content={"ok": False, "error": "output must be one of " +
                                      ", ".join(STYLES)})
    started = time.monotonic()
    try:
        model = resolve_model(model_override)
        out = extract_table(image_b64, model)
    except Exception as exc:  # endpoint unreachable, bad key, etc.
        log.error("chat endpoint failure (502): %s", exc)
        return JSONResponse(status_code=502, content={"ok": False, "error": str(exc)[:300]})
    table = out["table"] or {}
    elapsed_ms = int((time.monotonic() - started) * 1000)
    status = 200 if out["ok"] else 422
    log.info("done: ok=%s %s steps=%d src=%s style=%s %dms%s", out["ok"],
             grid_summary(table), out["steps"], source, style, elapsed_ms,
             "" if out["ok"] else " errors=" + "; ".join(out["errors"][:3]))
    if style == "html":
        return HTMLResponse(render_page(image_b64, out, elapsed_ms), status_code=status)
    if style == "markdown":
        # body IS the markdown table — text, not JSON
        if table.get("cells"):
            return PlainTextResponse(otsl_render.render_markdown(table),
                                    status_code=status, media_type="text/markdown")
        return JSONResponse(status_code=422, content={
            "ok": False, "error": "no table produced: " + "; ".join(out["errors"][:5])})
    content = {"ok": out["ok"], "cols": table.get("cols"), "rows": table.get("rows"),
               "cells": table.get("cells"),
               "meta": {"model": model, "steps": out["steps"], "image_src": source,
                        "elapsed_ms": elapsed_ms,
                        "errors": out["errors"][:5]}}
    if table.get("cells"):
        if style == "all":
            content["table_markdown"] = otsl_render.render_markdown(table)
            content["table_html"] = otsl_render.render_html(table)
    return JSONResponse(status_code=status, content=content)


app = FastAPI(title="otsl-table-api", version="1.1.0",
              description="Agentic OTSL table-structure extraction (arXiv:2305.03393) "
                          "against any OpenAI-compatible chat server. Send a table crop as "
                          "JSON {\"image\": base64-or-path}, or as raw bytes with an image/* "
                          "content type (file upload in this UI).")


class ExtractionRequest(BaseModel):
    image: str = Field(
        ...,
        description="base64-encoded image, or an absolute file path readable by the server",
        examples=["/data/tables/page_1_table_1.jpeg"])
    model: Optional[str] = Field(
        None,
        description="per-request model id override; defaults to OTSL_MODEL_ID or "
                    "auto-detection from {base}/models")
    output: Optional[str] = Field(
        None, description="output style (default markdown): json (json body) | "
                          "markdown (body is the markdown table, text/markdown; "
                          "JSON error body when invalid) | html (rendered page) | "
                          "all (json + both renderings)",
        json_schema_extra={"enum": ["markdown", "json", "html", "all"],
                           "default": "markdown"},
        examples=["markdown"])


class Cell(BaseModel):
    token: str = Field(description="fcel | ecel | lcel | ucel | xcel | nl")
    text: str = Field(description="cell content, verbatim; empty for ecel/nl")


class ResponseMeta(BaseModel):
    model: str
    steps: int
    image_src: str = Field(description="path | base64 | bytes")
    elapsed_ms: int
    errors: List[str]


class ExtractionResponse(BaseModel):
    ok: bool = Field(description="true only when the OTSL validator accepted the table")
    cols: Optional[int]
    rows: Optional[int]
    cells: Optional[List[Cell]]
    table_markdown: Optional[str] = Field(
        None, description="markdown pipe table (output=all only; output=markdown "
                          "returns the table as the whole text body instead)")
    table_html: Optional[str] = Field(
        None, description="HTML table with colspan/rowspan merges (output=all)")
    meta: ResponseMeta


@app.get("/health")
def health():
    return {"ok": True, "base_url": env("OTSL_BASE_URL"),
            "model": env("OTSL_MODEL_ID") or "auto-detect"}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def landing():
    return HTMLResponse(LANDING_HTML)


@app.post("/agentic-table-extraction",
          openapi_extra={
              "requestBody": {
                  "required": True,
                  "content": {
                      "multipart/form-data": {
                          "schema": {"type": "object", "properties": {
                              "file": {"type": "string", "format": "binary",
                                       "description": "table crop image file"},
                              "output": {"type": "string",
                                         "enum": ["markdown", "json", "html", "all"],
                                         "default": "markdown",
                                         "description": "output style"}}}},
                      "application/json": {
                          "schema": {"$ref": "#/components/schemas/ExtractionRequest"},
                          "examples": {"path": {"summary": "server-side file path",
                                               "value": {"image": "/data/tables/page_1_table_1.jpeg"}},
                                       "base64": {"summary": "base64 image string",
                                                  "value": {"image": "<base64>"}}}},
                      "image/jpeg": {"schema": {"type": "string", "format": "binary"}},
                      "image/png": {"schema": {"type": "string", "format": "binary"}},
                  }},
              "responses": {
                  "200": {"description": "validated OTSL table",
                          "content": {"application/json": {
                              "schema": {"$ref": "#/components/schemas/ExtractionResponse"},
                              "example": {"ok": True, "cols": 3, "rows": 9,
                                          "cells": [{"token": "fcel", "text": "Sl. No."},
                                                    {"token": "nl", "text": ""}],
                                          "meta": {"model": "some-model", "steps": 2,
                                                   "image_src": "path", "elapsed_ms": 15000,
                                                   "errors": []}}}}},
                  "400": {"description": "bad input (missing image, not base64/path, non-JSON body)"},
                  "422": {"description": "loop did not converge; response carries the "
                                         "best-effort draft and its validator errors"},
                  "502": {"description": "chat endpoint unreachable or rejected the request"},
              }})
async def agentic_table_extraction(request: Request):
    content_type = request.headers.get("content-type") or ""
    accept = request.headers.get("accept") or ""
    explicit = bool(request.query_params.get("output"))
    style = request.query_params.get("output") or env("OTSL_OUTPUT", "markdown")
    if content_type.startswith("multipart/form-data"):
        form = await request.form()
        upload = form.get("file")
        # browsers send an empty file part when nothing is selected; ignore it
        body = await upload.read() if upload is not None else b""
        if body:
            content_type = upload.content_type or "image/jpeg"
        elif form.get("image"):
            body = json.dumps({"image": form.get("image")}).encode()
            content_type = "application/json"
        else:
            body, content_type = b"", None  # fall through to query image below
        if form.get("output"):
            style, explicit = form.get("output"), True
    else:
        body = await request.body()
        content_type = content_type or "application/json"
        if not explicit:
            try:
                field = json.loads(body or b"{}").get("output")
                if field:
                    style, explicit = field, True
            except ValueError:
                pass
    if (body is None or not body) and request.query_params.get("image"):
        body = json.dumps({"image": request.query_params.get("image")}).encode()
        content_type = "application/json"
    if body is None or not body:
        return JSONResponse(status_code=400, content={
            "ok": False, "error": "provide a file upload, an 'image' field, or ?image="})
    if not explicit and "text/html" in accept:
        style = "html"
    return await run_in_threadpool(handle_extraction, body, content_type, style)


def _custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema
    schema = get_openapi(title=app.title, version=app.version, description=app.description,
                        routes=app.routes)
    schemas = schema.setdefault("components", {}).setdefault("schemas", {})
    for model in (ExtractionRequest, Cell, ResponseMeta, ExtractionResponse):
        flat = model.model_json_schema(ref_template="#/components/schemas/{model}")
        for name, sub in flat.pop("$defs", {}).items():
            schemas[name] = sub
        schemas[model.__name__] = flat
    app.openapi_schema = schema
    return schema


app.openapi = _custom_openapi


def main():
    if not env("OTSL_BASE_URL"):
        sys.exit("OTSL_BASE_URL is required, e.g. https://llm.internal/v1")
    host, port = env("OTSL_HOST", "0.0.0.0"), int(env("OTSL_PORT", "8097"))
    print("otsl-table-api listening on %s:%d -> %s (log=%s)"
          % (host, port, env("OTSL_BASE_URL"), log.level), flush=True)
    uvicorn.run(app, host=host, port=port,
               log_level="debug" if log.level <= logging.DEBUG else "info")


if __name__ == "__main__":
    main()