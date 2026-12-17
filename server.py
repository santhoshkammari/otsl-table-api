#!/usr/bin/env python3
"""Agentic OTSL table-structure extraction service (FastAPI).

POST /agentic-table-extraction accepts a table crop (base64 string, file path, or
raw image bytes) and returns its structure as OTSL (arXiv:2305.03393). The agent
loop runs against any OpenAI-compatible chat endpoint (vLLM, TGI, llama.cpp, ...):
a one-shot draft, then a local OTSL syntax validator checks it, reported errors
are fed back (with the validate_otsl tool available) until the draft validates,
then a visual re-examination pass confirms grid and transcription.

Interactive API docs: http://host:port/docs (FastAPI auto-generated).

Environment configuration (nothing is hardcoded; all of it is input-time changeable):
  OTSL_BASE_URL    required  OpenAI-compatible base URL, e.g. https://host/v1
  OTSL_API_KEY    optional  bearer token sent to the chat endpoint
  OTSL_MODEL_ID   optional  model id; when unset it is auto-detected from {base}/models
  OTSL_MAX_STEPS  optional  agent loop budget, default 6
  OTSL_MAX_TOKENS optional  per-call completion cap, default 16384
  OTSL_TEMPERATURE optional  sampling temperature, default 0 (greedy)
  OTSL_THINKING   optional  "1" asks the server for reasoning tokens, default "0"
  OTSL_HOST       optional  listen address, default 0.0.0.0
  OTSL_PORT       optional  listen port, default 8097
  OTSL_OUTPUT     optional  default output style: json (default), markdown,
                    html (rendered page: image + drawn table), or all
  OTSL_LOG_LEVEL  optional  DEBUG for full agent-loop traces (image bytes,
                    draft summaries, validator errors, per-step decisions),
                    default INFO (one line per request)
A request may also override the model per call with {"model": "<id>"} and the
output style with {"output": "..."}, ?output=..., or a multipart "output" part.
Browsers sending Accept: text/html get the rendered page automatically.

Dependencies: fastapi, uvicorn (pip install -r requirements.txt).
"""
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
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.openapi.utils import get_openapi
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

TOOLS = [{"type": "function", "function": {
    "name": "validate_otsl",
    "description": "Check an OTSL table JSON against the arXiv:2305.03393 syntax rules "
                   "(token vocabulary, rectangular grid, nl row terminators, merge "
                   "neighbour rules, fcel/ecel text rules). Returns {valid, errors}. "
                   "Call it before answering.",
    "parameters": {"type": "object", "properties": {"json": {"type": "object"}},
                  "required": ["json"]}}}]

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


def chat_url():
    return env("OTSL_BASE_URL", "").rstrip("/") + "/chat/completions"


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


def chat(messages, model, with_tools=True):
    body = {"model": model,
            "max_tokens": int(env("OTSL_MAX_TOKENS", "16384")),
            "temperature": float(env("OTSL_TEMPERATURE", "0")),
            "chat_template_kwargs": {"enable_thinking": env("OTSL_THINKING", "0") == "1"},
            "messages": messages}
    if with_tools:
        body["tools"] = TOOLS
    headers = {"Content-Type": "application/json"}
    key = env("OTSL_API_KEY")
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(chat_url(), data=json.dumps(body).encode(), headers=headers)
    log.debug("chat -> %s model=%s tools=%s msgs=%d temp=%s", chat_url(), model,
              with_tools, len(messages), body["temperature"])
    with urllib.request.urlopen(req, timeout=300) as r:
        msg = json.load(r)["choices"][0]["message"]
    log.debug("chat <- content %s | tool_calls: %s",
              brief(msg.get("content")),
              [c["function"]["name"] for c in (msg.get("tool_calls") or [])] or "none")
    return msg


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


def reexamine(image_b64, draft, model):
    """Visual re-examination: re-read the image against the draft, return corrected JSON."""
    log.debug("phase 3: re-examining image against draft %s", grid_summary(draft))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
            {"type": "text", "text": "Draft OTSL: " + json.dumps(draft, ensure_ascii=False)}]},
        {"role": "assistant", "content": json.dumps(draft, ensure_ascii=False)},
        {"role": "user", "content":
            "Re-examine the image against this draft: check the grid count, every merge and "
            "every cell text verbatim (incl. Devanagari). If the draft is wrong anywhere, "
            "reply with ONLY the corrected JSON object; if fully correct, reply with ONLY the "
            "same JSON object."},
    ]
    return extract_json(chat(messages, model, with_tools=False).get("content"))


def one_shot_draft(image_b64, model):
    """Phase 1: single no-tools draft call (tools induce empty placeholder calls)."""
    log.debug("phase 1: one-shot draft, model=%s, image ~%d bytes", model,
              len(image_b64) * 3 // 4)
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
        {"type": "text", "text": DRAFT_PROMPT}]}]
    draft = extract_json(chat(messages, model, with_tools=False).get("content"))
    log.debug("phase 1: draft %s", grid_summary(draft) if draft else "unparseable")
    return draft


def finalize(image_b64, draft, model, steps):
    """Phase 3: visual re-examination, then the response."""
    checked = reexamine(image_b64, draft, model)
    ok_checked = bool(checked) and not validate_table(checked)
    if ok_checked:
        draft = checked
        log.debug("phase 3: re-examination replaced the draft (%s)", grid_summary(draft))
    else:
        log.debug("phase 3: re-examination kept the draft (checked=%s, valid=%s)",
                  bool(checked), ok_checked)
    return {"ok": True, "table": draft, "steps": steps, "errors": []}


def correction_prompt(errs):
    """Error-class-aware correction instruction."""
    joined = "; ".join(errs[:8])
    structural = any("entries" in e or "rows" in e for e in errs)
    if structural:
        return ("The validator rejected the draft on grid structure: " + joined +
                ". Re-count the rows and columns from the image (every horizontal band is "
                "one row; every vertical strip one column), then output the complete "
                "corrected JSON object. Call validate_otsl on your fix; when it reports "
                "valid, reply with ONLY the corrected JSON object.")
    return ("The validator rejected the draft: " + joined +
            ". Fix the reported positions against the image, call validate_otsl on your "
            "fix; when it reports valid, reply with ONLY the corrected JSON object.")


def extract_table(image_b64, model):
    max_steps = int(env("OTSL_MAX_STEPS", "6"))
    log.debug("loop start: model=%s budget=%d steps, image ~%d bytes", model,
              max_steps, len(image_b64) * 3 // 4)
    draft = one_shot_draft(image_b64, model)
    steps = 1
    if draft is not None:
        errs = validate_table(draft)
        if not errs:
            log.debug("loop: draft VALID at step 1 -> finalize")
            return finalize(image_b64, draft, model, steps)
        log.debug("loop: draft INVALID: %s", "; ".join(errs[:8]))
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
                {"type": "text", "text": "Draft OTSL: " + json.dumps(draft, ensure_ascii=False)}]},
            {"role": "assistant", "content": json.dumps(draft, ensure_ascii=False)},
            {"role": "user", "content": correction_prompt(errs)},
        ]
    else:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
                {"type": "text", "text":
                    "Your previous reply was not a JSON object. Extract this table as OTSL "
                    "(rules in your instructions). Call validate_otsl until valid, then reply "
                    "with ONLY the final JSON object."}]},
        ]
    last = draft
    prev_dump = None
    while steps < max_steps:
        steps += 1
        log.debug("loop: correction step %d/%d", steps, max_steps)
        msg = chat(messages, model)
        calls = msg.get("tool_calls") or []
        if calls:
            messages.append({"role": "assistant", "content": msg.get("content") or "",
                            "tool_calls": calls})
            for c in calls:
                if c["function"]["name"] == "validate_otsl":
                    try:
                        cand = (json.loads(c["function"]["arguments"]).get("json")) or {}
                        log.debug("loop: tool validate_otsl(%s)", brief(cand))
                        errs = validate_table(cand) if cand else ["empty draft"]
                    except ValueError:
                        errs = ["tool arguments are not valid JSON"]
                    if not errs:
                        log.debug("loop: tool candidate VALID at step %d -> finalize", steps)
                        return finalize(image_b64, cand, model, steps)
                    log.debug("loop: tool candidate INVALID: %s", "; ".join(errs[:5]))
                    result = {"valid": False, "errors": errs}
                else:
                    log.debug("loop: unknown tool requested: %s",
                              c["function"].get("name"))
                    result = {"valid": False, "errors": ["unknown tool"]}
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                "content": json.dumps(result, ensure_ascii=False)})
            continue
        cand = extract_json(msg.get("content"))
        if cand:
            last = cand
            errs = validate_table(cand)
            dump = json.dumps(cand, sort_keys=True)
            log.debug("loop: step %d reply %s", steps,
                      "VALID -> finalize" if not errs else "INVALID: " + "; ".join(errs[:5]))
            if not errs:
                return finalize(image_b64, cand, model, steps)
            messages.append(msg)
            if dump == prev_dump:
                log.debug("loop: step %d repeated the previous reply verbatim; "
                          "sending a stricter nudge", steps)
                messages.append({"role": "user", "content":
                    "You sent the SAME invalid JSON again. Stop re-sending it. "
                    "Concrete errors to fix: " + "; ".join(errs[:5]) +
                    ". Re-read the image row by row (every horizontal line of the "
                    "table is one row) and output a DIFFERENT, corrected JSON object."})
            else:
                messages.append({"role": "user", "content": correction_prompt(errs)})
            prev_dump = dump
        else:
            log.debug("loop: step %d reply had no JSON object", steps)
            messages.append(msg)
            messages.append({"role": "user", "content":
                "No JSON found. Reply with ONLY the OTSL JSON object."})
    errs = validate_table(last) if last else ["no valid OTSL output in %d steps" % max_steps]
    log.debug("loop: EXHAUSTED budget (%d steps), best-effort %s, errors: %s",
              steps, grid_summary(last), "; ".join(errs[:5]))
    return {"ok": False, "table": last, "steps": steps, "errors": errs}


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
     <option value="html" selected>html (drawn table)</option>
     <option value="markdown">markdown</option>
     <option value="json">json</option>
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
        None, description="output style: json (json body) | markdown (body is the "
                          "markdown table, text/markdown) | html (rendered page) | "
                          "all (json + both renderings)",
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
                                         "enum": ["json", "markdown", "html", "all"],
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
    style = request.query_params.get("output") or env("OTSL_OUTPUT", "json")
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