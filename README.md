# otsl-table-api

Agentic table-structure extraction: send a table crop, get OTSL (arXiv:2305.03393) back.
Two entry points, one shared validator (`otsl_rules.py`):

- **Harness loop** (`runner.py`) — four agents driven by one Python loop over the
  OpenCode harness. No SDK, no HTTP server.
- **HTTP API service** (`server.py`) — FastAPI + uvicorn on the OpenAI Agents SDK,
  for calling the extractor over HTTP from anything.

## The loop

```
drafter        one shot: image -> draft OTSL JSON
grid_checker   draws boundary lines on the image, verifies rows/cols/merges -> bugs or NONE
bug_collector  crops/zooms, reads text, verifies every cell -> bugs or NONE
fixer          applies the reported bugs -> corrected JSON
```

Stop when BOTH verifiers report no bugs. `otsl_rules.check` is a cheap shape
pre-filter, never the stop signal. Max 20 rounds.

The session runs locally (image, output, tools, gate on one filesystem); only
inference goes to the model server via the `gpu4` provider. Drawing/cropping use
`tools/draw_grid.py` and `tools/crop.py` through the harness bash tool.

## Usage

```bash
pip install -r requirements.txt

# extract one table (harness loop)
python3 runner.py path/to/table.png out.json [--model gpu4/Qwen4-35B-A3B] [--rounds 20]

# benchmark against the reviewed ground truth
python3 bench/bench_runner.py [--limit N] [--concurrency 4]
```

## HTTP API service

`server.py` — FastAPI + uvicorn on the OpenAI Agents SDK. `POST
/agentic-table-extraction` accepts a table crop as a base64 string, a file path,
or raw image bytes, and returns its structure as OTSL. Agent loop: tool-free
draft → corrector with tools (`validate_otsl`, `crop_region`, `zoom_region`) that
fixes validator errors until the table validates → visual re-examination pass.
If the loop never produces a valid table it answers `422` with the last
validator errors — never a guess. Interactive docs at `/docs`.

```bash
OTSL_BASE_URL=http://127.0.0.1:8094/v1 OTSL_MODEL_ID=Qwen4-35B-A3B \
  .venv/bin/python server.py            # listens on :8097

curl -s localhost:8097/agentic-table-extraction \
     -H 'Content-Type: application/json' \
     -d '{"image": "/data/tables/page_1_table_1.jpeg"}'
```

### Output styles

Set per request (body field `output`, `?output=`, or multipart part) or globally
with `OTSL_OUTPUT`. Errors (400/422/502) are always JSON.

| style | response body |
|---|---|
| `markdown` (default) | plain text (`text/markdown`): the pipe table only — JSON error body when the table is invalid |
| `json` | JSON: `ok`, `cols`, `rows`, `cells`, `meta` |
| `html` | self-contained page: original image + drawn table (colspan/rowspan merges) + markdown + JSON |
| `all` | JSON with everything: cells + `table_markdown` + `table_html` + meta |

Browsers sending `Accept: text/html` without an explicit style get the rendered page.

### Configuration (all env-driven, nothing hardcoded)

| var | default | what |
|---|---|---|
| `OTSL_BASE_URL` | — (required) | OpenAI-compatible chat endpoint, e.g. `http://host:8094/v1` |
| `OTSL_API_KEY` | unset | bearer token for the chat endpoint |
| `OTSL_MODEL_ID` | auto | model id; auto-detected from `{base}/models` when unset |
| `OTSL_MAX_STEPS` | 20 | outer correction rounds (self-stops on valid output or a stuck repeat) |
| `OTSL_MAX_TURNS` | 20 | agent turns (tool iterations) per correction round |
| `OTSL_MAX_TOKENS` | 16384 | per-call completion cap |
| `OTSL_TEMPERATURE` | 0 | sampling temperature |
| `OTSL_THINKING` | 0 | `1` requests reasoning tokens when the server supports them |
| `OTSL_OUTPUT` | markdown | default output style: markdown / json / html / all |
| `OTSL_LOG_LEVEL` | INFO | `DEBUG` traces the whole agent loop |
| `OTSL_HOST` / `OTSL_PORT` | `0.0.0.0` / `8097` | listen address |

Per-request model override: add `"model": "<id>"` to the JSON body.
Copy `.env.example` to `.env` and fill in for a persistent setup. A Dockerfile
is provided for containerised runs.

## Layout

| path | what |
|---|---|
| `runner.py` | four-agent drafter/verifier/fixer loop (harness) |
| `server.py` | FastAPI HTTP API service (OpenAI Agents SDK) |
| `otsl_rules.py` | basic OTSL syntax sanity gate (`check()`) |
| `otsl_render.py` | markdown/HTML rendering of an OTSL table |
| `tools/draw_grid.py` | draw grid boundary lines on an image |
| `tools/crop.py` | crop a region out of an image |
| `bench/bench_runner.py` | GT benchmark driver (grid/token/text match + latency) |
| `bench/data/` | reviewed GT JSONs + table crop images |
| `bench/results/runner/` | benchmark outputs |
| `tests/` | unit tests (`python -m unittest discover -s tests`) |

## Benchmark (10 GT images, gpu4/Qwen4-35B-A3B)

| metric | result |
|---|---|
| converged | 10/10 |
| grid_match | 10/10 |
| token_match | 8/10 |
| text_match | 0.994 |
| rounds | mean 2 (max 3) |

The 2 token misses are hard crops (degraded augmented image; split/multi-line
cell), not loop failures — grid matched 10/10 everywhere.

## License

See [LICENSE](LICENSE).