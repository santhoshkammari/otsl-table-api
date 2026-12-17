#!/usr/bin/env python3
"""Benchmark harness for the OTSL table-extraction API.

Sends every image in --images through the API and (when --gt is given) scores
the result against reviewed ground-truth JSONs:

  grid accuracy    cols x rows exactly equal to GT
  token accuracy   cell token sequence (incl. nl) identical to GT
  text accuracy    fcel cell texts identical to GT (only when tokens align)
  convergence     fraction of requests answered ok:true (validator-gated)

Latency (wall clock per request) and step counts are collected and summarised
(min / mean / median / p90 / p95 / max). Nothing is hardcoded: API URL, image
dir, GT dir and concurrency are all CLI inputs.

Usage:
  python3 bench/benchmark.py --api http://localhost:8097 \
      --images /path/to/images --gt /path/to/gt [--concurrency 4] \
      [--limit N] [--report results.json] [--no-gt]
"""
import argparse
import concurrent.futures
import json
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request


def call_api(api_url, image_path, timeout=600):
    body = json.dumps({"image": str(image_path)}).encode()
    req = urllib.request.Request(api_url.rstrip("/") + "/agentic-table-extraction",
                                data=body, headers={"Content-Type": "application/json"})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload, status = json.load(r), r.status
    except urllib.error.HTTPError as e:  # 422 non-convergence carries a body
        payload = json.loads(e.read() or b"{}")
        status = e.code
    except Exception as exc:
        return {"error": str(exc)[:200], "elapsed_s": time.monotonic() - started}
    return {"status": status, "payload": payload,
            "elapsed_s": time.monotonic() - started}


def score(result, gt):
    """Compare one API result against one GT record dict."""
    out = {"grid_match": False, "token_match": False, "text_match": None,
           "steps": None, "ok": False}
    if "error" in result:
        return out
    p = result["payload"]
    out["ok"] = bool(p.get("ok"))
    out["steps"] = (p.get("meta") or {}).get("steps")
    g = gt.get("json") or {}
    if p.get("cols") == g.get("cols") and p.get("rows") == g.get("rows"):
        out["grid_match"] = True
    gt_tokens = [c.get("token") for c in (g.get("cells") or [])]
    api_tokens = [c.get("token") for c in (p.get("cells") or [])]
    if api_tokens == gt_tokens:
        out["token_match"] = True
        gt_texts = [c.get("text") for c in (g.get("cells") or [])]
        api_texts = [c.get("text") for c in (p.get("cells") or [])]
        same = [a == b for a, b in zip(gt_texts, api_texts)]
        out["text_match"] = sum(same) / len(same) if same else None
    return out


def pct(values, q):
    if not values:
        return None
    s = sorted(values)
    i = min(len(s) - 1, int(q * len(s)))
    return s[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", required=True, help="base URL of the extraction API")
    ap.add_argument("--images", required=True, help="directory of table crop images")
    ap.add_argument("--gt", help="directory of reviewed GT JSONs (<stem>.json with 'json' key)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="stop after N images (0 = all)")
    ap.add_argument("--report", default="", help="write JSON report to this path")
    ap.add_argument("--no-gt", action="store_true", help="latency/reliability only")
    args = ap.parse_args()

    images = sorted(p for p in pathlib.Path(args.images).iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"))
    if args.limit:
        images = images[:args.limit]
    gt_dir = pathlib.Path(args.gt) if args.gt and not args.no_gt else None

    def work(path):
        res = call_api(args.api, path)
        entry = {"image": path.name, "elapsed_s": round(res["elapsed_s"], 2)}
        if "error" in res:
            entry.update({"error": res["error"]})
            return entry
        p = res["payload"]
        entry.update({"status": res["status"], "ok": bool(p.get("ok")),
                      "steps": (p.get("meta") or {}).get("steps"),
                      "server_ms": (p.get("meta") or {}).get("elapsed_ms"),
                      "grid": [p.get("cols"), p.get("rows")],
                      "errors": (p.get("meta") or {}).get("errors")})
        if gt_dir:
            gt_file = gt_dir / (path.stem + ".json")
            if gt_file.exists():
                entry["score"] = score(res, json.loads(gt_file.read_text()))
            else:
                entry["score"] = None  # no GT for this image
        return entry

    print("benchmarking %d images against %s (concurrency %d)"
          % (len(images), args.api, args.concurrency), flush=True)
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = {pool.submit(work, p): p for p in images}
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            entry = fut.result()
            results.append(entry)
            print("[%d/%d] %s %.1fs ok=%s" % (i, len(images), entry["image"],
                  entry["elapsed_s"], entry.get("ok")), flush=True)

    results.sort(key=lambda e: e["image"])
    lat = [e["elapsed_s"] for e in results if "elapsed_s" in e]
    steps = [e["steps"] for e in results if e.get("steps")]
    scored = [e for e in results if e.get("score")]
    summary = {
        "n": len(results),
        "converged_ok": sum(1 for e in results if e.get("ok")),
        "errors": sum(1 for e in results if e.get("error")),
        "latency_s": {"min": min(lat), "mean": round(statistics.mean(lat), 2),
                     "median": round(statistics.median(lat), 2),
                     "p90": round(pct(lat, 0.90), 2), "p95": round(pct(lat, 0.95), 2),
                     "max": max(lat)} if lat else None,
        "steps": {"mean": round(statistics.mean(steps), 2), "max": max(steps)} if steps else None,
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
    mismatches = [e["image"] for e in scored if not e["score"]["grid_match"]]
    if mismatches:
        print("grid mismatches (%d):" % len(mismatches))
        for m in mismatches:
            print("  -", m)
    if args.report:
        pathlib.Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.report).write_text(
            json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False))
        print("report written to", args.report)


if __name__ == "__main__":
    sys.exit(main())