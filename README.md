# otsl-table-api

Agentic table-structure extraction: send a table crop, get OTSL (arXiv:2305.03393) back.
Four agents driven by one Python loop over the OpenCode harness — no SDK, no HTTP server.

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
pip install -r requirements.txt   # httpx + pillow

# extract one table
python3 runner.py path/to/table.png out.json [--model gpu4/Qwen4-35B-A3B] [--rounds 20]

# benchmark against the reviewed ground truth
python3 bench/bench_runner.py [--limit N] [--concurrency 4]
```

## Layout

| path | what |
|---|---|
| `runner.py` | four-agent drafter/verifier/fixer loop |
| `otsl_rules.py` | basic OTSL syntax sanity gate (`check()`) |
| `tools/draw_grid.py` | draw grid boundary lines on an image |
| `tools/crop.py` | crop a region out of an image |
| `bench/bench_runner.py` | GT benchmark driver (grid/token/text match + latency) |
| `bench/data/` | reviewed GT JSONs + table crop images |
| `bench/results/runner/` | benchmark outputs |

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