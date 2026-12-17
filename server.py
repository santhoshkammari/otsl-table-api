#!/usr/bin/env python3
"""Agentic OTSL table-structure extraction service.

POST /agentic-table-extraction accepts a table crop (base64 string, file path, or
raw image bytes) and returns its structure as OTSL (arXiv:2305.03393). The agent
loop runs against any OpenAI-compatible chat endpoint (vLLM, TGI, llama.cpp, ...):
a one-shot draft, then a local OTSL syntax validator checks it, reported errors
are fed back (with the validate_otsl tool available) until the draft validates,
then a visual re-examination pass confirms grid and transcription. Standard
library only; no other dependencies.

Environment configuration (nothing is hardcoded; all of it is input-time changeable):
  OTSL_BASE_URL    required  OpenAI-compatible base URL, e.g. https://host/v1
  OTSL_API_KEY    optional  bearer token sent to the chat endpoint
  OTSL_MODEL_ID   optional  model id; when unset it is auto-detected from {base}/models
  OTSL_MAX_STEPS  optional  agent loop budget, default 6
  OTSL_MAX_TOKENS optional  per-call completion cap, default 8192
  OTSL_TEMPERATURE optional  sampling temperature, default 0 (greedy)
  OTSL_THINKING   optional  "1" asks the server for reasoning tokens, default "0"
  OTSL_HOST       optional  listen address, default 0.0.0.0
  OTSL_PORT       optional  listen port, default 8097
A request may also override the model per call with {"model": "<id>"}.
"""
import base64
import json
import os
import pathlib
import re
import sys
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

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


def env(name, default=None):
    return os.environ.get(name, default)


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
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["choices"][0]["message"]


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


def extract_json(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except ValueError:
        return repair_json(m.group(0))


def reexamine(image_b64, draft, model):
    """Visual re-examination: re-read the image against the draft, return corrected JSON."""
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


DRAFT_PROMPT = """This image is a crop of one table from an Indian tender/PQC document. Output the table structure as OTSL (Optimized Table Tokenization, arXiv:2305.03393). Reply with ONLY a JSON object:
{"cols": <grid column count>, "rows": <grid row count>, "cells": [{"token": "fcel|ecel|lcel|ucel|xcel|nl", "text": "<cell content, empty string if none>"}]}
Tokens: fcel = cell with content starting a grid row; ecel = empty cell in a row; lcel = position covered by a horizontal merge (look left); ucel = position covered by a vertical merge (look up); xcel = 2-D merged span covering its whole area; nl = end-of-row marker. List cells in reading order (left to right, top to bottom): every row lists exactly cols entries — one per grid position, merged positions included as lcel/ucel/xcel — followed by exactly one {"token": "nl", "text": ""} entry. Transcribe every visible text verbatim, including Hindi/Devanagari. No prose, no markdown fence."""


def one_shot_draft(image_b64, model):
    """Phase 1: single no-tools draft call (tools induce empty placeholder calls)."""
    messages = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
        {"type": "text", "text": DRAFT_PROMPT}]}]
    return extract_json(chat(messages, model, with_tools=False).get("content"))


def finalize(image_b64, draft, model, steps):
    """Phase 3: visual re-examination, then the response."""
    checked = reexamine(image_b64, draft, model)
    if checked and not validate_table(checked):
        draft = checked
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
    draft = one_shot_draft(image_b64, model)
    steps = 1
    if draft is not None:
        errs = validate_table(draft)
        if not errs:
            return finalize(image_b64, draft, model, steps)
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
    while steps < max_steps:
        steps += 1
        msg = chat(messages, model)
        calls = msg.get("tool_calls") or []
        if calls:
            messages.append({"role": "assistant", "content": msg.get("content") or "",
                            "tool_calls": calls})
            for c in calls:
                if c["function"]["name"] == "validate_otsl":
                    try:
                        cand = (json.loads(c["function"]["arguments"]).get("json")) or {}
                        errs = validate_table(cand) if cand else ["empty draft"]
                    except ValueError:
                        errs = ["tool arguments are not valid JSON"]
                    if not errs:
                        return finalize(image_b64, cand, model, steps)
                    result = {"valid": False, "errors": errs}
                else:
                    result = {"valid": False, "errors": ["unknown tool"]}
                messages.append({"role": "tool", "tool_call_id": c["id"],
                                "content": json.dumps(result, ensure_ascii=False)})
            continue
        cand = extract_json(msg.get("content"))
        if cand:
            last = cand
            errs = validate_table(cand)
            if not errs:
                return finalize(image_b64, cand, model, steps)
            messages.append(msg)
            messages.append({"role": "user", "content": correction_prompt(errs)})
        else:
            messages.append(msg)
            messages.append({"role": "user", "content":
                "No JSON found. Reply with ONLY the OTSL JSON object."})
    errs = validate_table(last) if last else ["no valid OTSL output in %d steps" % max_steps]
    return {"ok": False, "table": last, "steps": steps, "errors": errs}


def load_image(body, content_type):
    """Return (base64, model_override, source_label) or (None, error)."""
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


class Handler(BaseHTTPRequestHandler):
    server_version = "otsl-table-api/1.0"

    def send_json(self, code, payload):
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            self.send_json(200, {"ok": True,
                                 "base_url": env("OTSL_BASE_URL"),
                                 "model": env("OTSL_MODEL_ID") or "auto-detect"})
        else:
            self.send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path != "/agentic-table-extraction":
            return self.send_json(404, {"ok": False, "error": "not found"})
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        image_b64, model_override, source = load_image(body, self.headers.get("Content-Type"))
        if image_b64 is None:
            return self.send_json(400, {"ok": False, "error": model_override})
        started = time.monotonic()
        try:
            model = resolve_model(model_override)
            out = extract_table(image_b64, model)
        except Exception as exc:  # endpoint unreachable, bad key, etc.
            return self.send_json(502, {"ok": False, "error": str(exc)[:300]})
        table = out["table"] or {}
        self.send_json(200 if out["ok"] else 422, {
            "ok": out["ok"], "cols": table.get("cols"), "rows": table.get("rows"),
            "cells": table.get("cells"),
            "meta": {"model": model, "steps": out["steps"], "image_src": source,
                     "elapsed_ms": int((time.monotonic() - started) * 1000),
                     "errors": out["errors"][:5]}})

    def log_message(self, fmt, *args):
        sys.stderr.write("%s %s\n" % (self.address_string(), fmt % args))


def main():
    if not env("OTSL_BASE_URL"):
        sys.exit("OTSL_BASE_URL is required, e.g. https://llm.internal/v1")
    host, port = env("OTSL_HOST", "0.0.0.0"), int(env("OTSL_PORT", "8097"))
    print("otsl-table-api listening on %s:%d -> %s" % (host, port, env("OTSL_BASE_URL")),
          flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()