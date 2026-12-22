#!/usr/bin/env python3
"""Benchmark runner.extract against the reviewed GT (same metrics as bench/benchmark.py).

Each image goes through the four-agent loop; the resulting OTSL JSON is scored against
bench/data/gt/<stem>.json on grid / token / text match, plus convergence + latency.

Usage:
  python3 bench/bench_runner.py [--limit N] [--rounds 20] [--model gpu4/Qwen4-35B-A3B]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import pathlib
import statistics
import sys
import time

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from runner import extract, MODEL  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff")


def score(out: dict, gt: dict) -> dict:
    g = gt.get("json") or {}
    res = {"grid_match": False, "token_match": False, "text_match": None}
    if out.get("cols") == g.get("cols") and out.get("rows") == g.get("rows"):
        res["grid_match"] = True
    gt_tokens = [c.get("token") for c in (g.get("cells") or [])]
    out_tokens = [c.get("token") for c in (out.get("cells") or [])]
    if out_tokens == gt_tokens:
        res["token_match"] = True
        gt_texts = [c.get("text") for c in (g.get("cells") or [])]
        out_texts = [c.get("text") for c in (out.get("cells") or [])]
        same = [a == b for a, b in zip(gt_texts, out_texts)]
        res["text_match"] = sum(same) / len(same) if same else None
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark the OpenCode-harness runner")
    ap.add_argument("--images", default=str(REPO / "bench/data/images"))
    ap.add_argument("--gt", default=str(REPO / "bench/data/gt"))
    ap.add_argument("--out-dir", default=str(REPO / "bench/results/runner"))
    ap.add_argument("--limit", type=int, default=0, help="stop after N images (0 = all)")
    ap.add_argument("--rounds", type=int, default=20)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--report", default="")
    args = ap.parse_args()

    images = sorted(p for p in pathlib.Path(args.images).iterdir() if p.suffix.lower() in IMG_EXT)
    if args.limit:
        images = images[:args.limit]
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = pathlib.Path(args.gt)

    print(f"benchmarking {len(images)} images (model={args.model}, max_rounds={args.rounds}, "
          f"concurrency={args.concurrency})", flush=True)

    def work(img):
        out_path = out_dir / (img.stem + ".json")
        t0 = time.monotonic()
        err = None
        try:
            ok, rounds = extract(str(img), str(out_path), model=args.model,
                                max_rounds=args.rounds, verbose=False)
        except Exception as exc:
            ok, rounds, err = False, 0, str(exc)[:200]
        elapsed = round(time.monotonic() - t0, 1)
        sc = None
        gt_file = gt_dir / (img.stem + ".json")
        if gt_file.exists() and out_path.exists():
            try:
                sc = score(json.loads(out_path.read_text()), json.loads(gt_file.read_text()))
            except Exception:
                sc = None
        entry = {"image": img.name, "converged": ok, "rounds": rounds,
                 "elapsed_s": elapsed, "score": sc}
        if err:
            entry["error"] = err
        return entry

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(work, img): img for img in images}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            entry = fut.result()
            results.append(entry)
            g = entry["score"]["grid_match"] if entry.get("score") else None
            print(f"[{i}/{len(images)}] {entry['image']} converged={entry['converged']} "
                  f"rounds={entry['rounds']} {entry['elapsed_s']}s grid={g}", flush=True)

    lat = [e["elapsed_s"] for e in results]
    rnd = [e["rounds"] for e in results if e.get("rounds")]
    scored = [e for e in results if e.get("score")]
    summary = {
        "n": len(results),
        "converged": sum(1 for e in results if e["converged"]),
        "errors": sum(1 for e in results if e.get("error")),
        "rounds": {"mean": round(statistics.mean(rnd), 2), "max": max(rnd)} if rnd else None,
        "latency_s": {"min": min(lat), "mean": round(statistics.mean(lat), 1),
                      "median": round(statistics.median(lat), 1), "max": max(lat)} if lat else None,
    }
    if scored:
        summary["accuracy"] = {
            "n_scored": len(scored),
            "grid_match": sum(1 for e in scored if e["score"]["grid_match"]),
            "token_match": sum(1 for e in scored if e["score"]["token_match"]),
            "text_match_mean": round(statistics.mean(
                [e["score"]["text_match"] for e in scored
                 if e["score"]["text_match"] is not None] or [0]), 4),
        }
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))

    if args.report:
        pathlib.Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.report).write_text(
            json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False))
        print("report written to", args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())