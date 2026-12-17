# otsl-table-api

Agentic table-structure extraction behind one HTTP endpoint. Send a table crop, get OTSL
(arXiv:2305.03393) back. Runs against any OpenAI-compatible chat server (vLLM, TGI,
llama.cpp, …). FastAPI + uvicorn; extraction logic itself is dependency-free Python.

Interactive docs at `/docs` (auto-generated OpenAPI).

## What it does

- `POST /agentic-table-extraction` accepts a table crop as a base64 string, a file path,
  or raw image bytes.
- An agent loop runs on the configured model: draft → local OTSL syntax validator (called
  by the model as a tool) → error feedback → revision → visual re-examination pass.
- Returns `{"cols", "rows", "cells"}`. If the loop never produces a syntactically valid
  table it answers `422` with `ok: false` and the last validator errors — never a guess.

## Architecture

![Architecture](docs/architecture.svg)

Two moving parts, both small:

- **HTTP layer** — `server.py`, FastAPI on uvicorn. Parses the three input
  modes, resolves the model (env or per-request override), runs the loop on a
  worker thread, serialises.
- **Validator** — `otsl_rules.py`, a pure function implementing the OTSL syntax rules of
  the paper (vocabulary, rectangular grid, `nl` row terminators, backward-looking merge
  neighbours, `fcel`/`ecel` text rules). Exposed to the model as the `validate_otsl`
  tool; its error list is what drives self-correction.

Connection settings (base URL, API key, model id, loop budget, temperature, thinking,
listen address) all come from the environment — see [Configuration](#configuration).
Draw.io source of the diagram: `docs/architecture.drawio`.

## Agent loop (OpenAI Agents SDK)

![Agent loop](docs/agent-loop.svg)

The service runs on the **OpenAI Agents SDK** (`Agent`, `Runner`, `function_tool`)
against any OpenAI-compatible chat server:

1. Request arrives; image is attached to the first user message.
2. **Phase 1 — draft:** one `otsl-drafter` agent turn, no tools (with tools attached
   this model family tends to burn the turn on an empty placeholder call).
3. The local validator checks the draft. Valid → continue to re-examination.
4. **Phase 2 — correction (only when invalid):** an `otsl-corrector` agent session
   (`Runner.run`, up to `OTSL_MAX_TURNS` turns) works like a human inspector —
   INSPECT → VERIFY THE GRID → MERGES → VALIDATE → ANSWER — with four tools:
   - `validate_otsl(json_str)` — syntax-checks a candidate, returns `{valid, errors}`
   - `crop_region(x, y, w, h)` / `zoom_region(x, y, w, h)` — transcribe a pixel
     region of the image (2× when zoomed), for degraded or tiny cells
   - `draw_grid(y_lines, x_lines)` — draws candidate row/column boundary lines on
     the image and verifies they align with the real borders, reporting the real
     grid count, so the agent trusts a verified structure, not a first guess
   Validator errors (or a stricter nudge when the model repeats itself verbatim)
   go back in as the next user turn; up to `OTSL_MAX_STEPS` rounds (default 20),
   self-stopping on a valid table or a stuck repeat.
5. **Phase 3 — re-examination:** one drafter turn re-reads the image against the
   draft (grid count, merges, verbatim text) and may correct it.
6. Response is emitted; `meta` carries model, round/step count, input source,
   elapsed ms, remaining errors.

On exhaustion a validated intermediate draft is returned only if it passes the
validator, otherwise `422`.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
export OTSL_BASE_URL=https://llm.internal/v1   # any OpenAI-compatible server
export OTSL_MODEL_ID=some-model               # optional; auto-detected from /models
.venv/bin/python server.py                     # listens on 0.0.0.0:8097, docs at /docs
```

Container:

```bash
docker build -t otsl-table-api .
docker run -e OTSL_BASE_URL=https://llm.internal/v1 -p 8097:8097 otsl-table-api
```

## API

| endpoint | method | body |
|---|---|---|
| `/agentic-table-extraction` | POST | JSON `{"image": "<base64 or path>", "model": ..., "output": ...}`, multipart upload (`file` + optional `output` part), or raw bytes with `Content-Type: image/*` |
| `/` | GET | browser upload form → rendered result page |
| `/health` | GET | — |

### Output styles

`output` picks what the response body itself is — the model always produces OTSL,
and `otsl_render.py` converts it:

| style | response body |
|---|---|
| `json` (default) | JSON: `ok`, `cols`, `rows`, `cells`, `meta` |
| `markdown` | plain text (`text/markdown`): the pipe table only — no JSON wrapper |
| `html` | self-contained page: original image + drawn table (colspan/rowspan merges) + markdown + JSON |
| `all` | JSON with everything: cells + `table_markdown` + `table_html` + meta |

Set per request (body field, `?output=`, or multipart part) or globally with `OTSL_OUTPUT`.
Browsers sending `Accept: text/html` without an explicit style get the rendered page.
Errors (400/422/502) are always JSON.

```bash
# path
curl -s localhost:8097/agentic-table-extraction \
     -H 'Content-Type: application/json' \
     -d '{"image": "/data/tables/page_1_table_1.jpeg"}'

# base64
curl -s localhost:8097/agentic-table-extraction \
     -H 'Content-Type: application/json' \
     -d "{\"image\": \"$(base64 -w0 page_1_table_1.jpeg)\"}"

# raw bytes
curl -s localhost:8097/agentic-table-extraction \
     -H 'Content-Type: image/jpeg' --data-binary @page_1_table_1.jpeg

# multipart file upload
curl -s localhost:8097/agentic-table-extraction -F "file=@page_1_table_1.jpeg"
```

Response (`200`):

```json
{
  "ok": true,
  "cols": 3,
  "rows": 9,
  "cells": [{"token": "fcel", "text": "Clause"}, {"token": "nl", "text": ""}],
  "meta": {"model": "some-model", "steps": 3, "image_src": "path", "errors": []}
}
```

## Configuration

| variable | default | meaning |
|---|---|---|
| `OTSL_BASE_URL` | — (required) | OpenAI-compatible base URL |
| `OTSL_API_KEY` | unset | bearer token for the chat endpoint |
| `OTSL_MODEL_ID` | auto-detect | model id; unset ⇒ first id from `{base}/models` |
| `OTSL_MAX_STEPS` | 20 | outer correction rounds (self-stops on valid output or a stuck repeat) |
| `OTSL_MAX_TURNS` | 20 | agent turns (tool iterations) per correction round |
| `OTSL_MAX_TOKENS` | 16384 | per-call completion cap |
| `OTSL_TEMPERATURE` | 0 | sampling temperature |
| `OTSL_THINKING` | 0 | `1` requests reasoning tokens when the server supports them |
| `OTSL_OUTPUT` | json | default output style: json / markdown / html / all |
| `OTSL_LOG_LEVEL` | INFO | `DEBUG` traces the whole agent loop: image size, draft summaries, validator errors, per-step model calls, final decision |
| `OTSL_HOST` / `OTSL_PORT` | `0.0.0.0` / `8097` | listen address |

Per-request model override: add `"model": "<id>"` to the JSON body.

## Validation rules

From *Optimized Table Tokenization for Table Structure Recognition*
(Lysak et al., ICDAR 2023, arXiv:2305.03393):

- vocabulary `{fcel, ecel, lcel, ucel, xcel, nl}`
- rectangular grid: `rows` nl-terminated rows of exactly `cols` entries
- row 0 carries no `ucel`/`xcel`; column 0 carries no `lcel`/`xcel` (`ucel` allowed)
- `lcel` left-neighbour in `{lcel, fcel, ecel}`; `ucel` up-neighbour in
  `{ucel, fcel, ecel}`; `xcel` neighbours as per rule 3 of the paper
- `fcel` carries text, `ecel` carries none

## Limitations

- Syntax is guaranteed; semantic accuracy (grid count, transcription) is bounded by the
  configured model's vision on degraded scans. Treat output as a draft to review.
- One table crop per request; no streaming; no batching.

## Benchmark (94 reviewed tender-table crops)

Run with `bench/benchmark.py` against reviewed ground truth; report JSONs for
every loop variant tested are under `bench/results/`, and the 94 GT JSONs plus
10 representative sample crops ship under `bench/data/`:

```bash
python3 bench/benchmark.py --api http://localhost:8097 \
    --images bench/data/images --gt bench/data/gt --limit 10
```

Final configuration
(draft-first loop, nl-aware draft prompt, 6-step budget):

| metric | value |
|---|---|
| converged (`ok:true`, validator-gated) | 18 / 94 |
| best-effort table returned on 422 | 73 / 74 |
| grid-exact among converged | 12 (3 near ±1, 7 far) |
| text accuracy on token-exact tables | 0.99 |
| latency mean / median / p95 | 161 s / 154 s / 325 s |
| server errors / crashes | 0 |

What is guaranteed: every `200` response passed the OTSL validator; every
`422` carries the last draft plus its remaining errors; the server never
returns invalid syntax and never crashes under concurrent load.

What is bounded: grid accuracy on degraded scans is bounded by the model's
vision. The ground truth itself was produced with a manual review pass; the
loop's correction stage is the automatic version of that pass and rescues
simple tables reliably (all plain-grid tables converge in 2–3 steps), while
complex merged/faint-rule tables often stay at `422` with a best-effort draft.

## Repository layout

```
server.py          HTTP layer (FastAPI) + agent loop
otsl_rules.py      OTSL syntax validation (pure function)
otsl_render.py     OTSL → HTML (colspan/rowspan) + markdown renderers
requirements.txt   fastapi + uvicorn + python-multipart
tests/             validator + renderer unit tests
bench/             benchmark harness + result reports (bench/results/) + sample data
docs/              architecture + agent-loop diagrams (svg render, drawio source)
Dockerfile         minimal image
```

## License

MIT — see [LICENSE](LICENSE).