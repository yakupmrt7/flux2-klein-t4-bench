#!/usr/bin/env python
"""Run a list of bench.py configurations, one fresh process each, then summarize.

Every config runs in its own Python process so GPU memory, torch.compile caches and
quantized weights never leak from one config into the next. Finished configs are skipped
on re-run (pass --force to redo them), so a sweep interrupted by Kaggle's 12 h limit resumes.

    python sweep.py --out /kaggle/working/results            # whole distilled sweep
    python sweep.py --list                                   # show configs
    python sweep.py --only baseline compile int8-tr-wo-compile
    python sweep.py --out results -- --resolution 768        # extra args go to every bench.py call
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Distilled FLUX.2 klein 4B at its default 4 steps, 1024², fp16. Key: (description, bench.py args).
SWEEP = {
    "baseline": ("split, fp16 (reference)", []),
    "te-truncate": ("split, text encoder cut to 28 layers", ["--te-truncate"]),
    "compile": ("split, regional torch.compile", ["--compile", "regional"]),
    "int8-tr-wo": ("split, int8 weight-only transformer (eager)", ["--int8", "transformer"]),
    "int8-tr-wo-compile": ("split, int8 weight-only transformer + compile",
                           ["--int8", "transformer", "--compile", "regional"]),
    "int8-tr-dyn-compile": ("split, int8 dynamic (int8 matmuls) transformer + compile",
                            ["--int8", "transformer", "--int8-mode", "dynamic", "--compile", "regional"]),
    "single-fp16": ("1 GPU, everything fp16 (expected OOM)", ["--placement", "single"]),
    "offload": ("1 GPU, model CPU offload", ["--placement", "offload"]),
    "single-int8te": ("1 GPU, int8 + truncated text encoder", ["--placement", "single", "--int8", "te",
                                                                "--te-truncate"]),
    "single-int8te-compile": ("1 GPU, int8 + truncated text encoder, compile",
                              ["--placement", "single", "--int8", "te", "--te-truncate", "--compile", "regional"]),
    "single-int8all-compile": ("1 GPU, int8 text encoder + transformer, truncated, compile",
                               ["--placement", "single", "--int8", "all", "--te-truncate", "--compile", "regional"]),
    "compile-autotune": ("split, regional compile with max-autotune (slow to compile)",
                         ["--compile", "regional", "--compile-mode", "max-autotune-no-cudagraphs"]),
}
BASE_ARGS = ["--variant", "distilled"]


def parsed(args):
    sys.path.insert(0, str(HERE))
    import bench
    return bench.parse_args(args)


def run_name(args):
    return parsed(args).name


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="results")
    p.add_argument("--only", nargs="+", choices=list(SWEEP), help="Run just these configs")
    p.add_argument("--skip", nargs="+", choices=list(SWEEP), default=[], help="Leave these out")
    p.add_argument("--force", action="store_true", help="Re-run configs that already have a result.json")
    p.add_argument("--timeout-min", type=float, default=60, help="Kill a config after this many minutes")
    p.add_argument("--list", action="store_true")
    args, extra = p.parse_known_args()
    extra = [a for a in extra if a != "--"]

    keys = [k for k in (args.only or SWEEP) if k not in args.skip]
    plan = [(k, SWEEP[k][0], BASE_ARGS + SWEEP[k][1] + extra + ["--out", args.out]) for k in keys]
    if args.list:
        for k, desc, a in plan:
            print(f"{k:24s} {desc}\n{'':24s} -> {run_name(a)}")
        return 0

    log = []
    for i, (k, desc, a) in enumerate(plan, 1):
        res = Path(args.out) / run_name(a) / "result.json"
        if res.exists() and not args.force:
            status = json.loads(res.read_text()).get("status")
            print(f"[sweep] {i}/{len(plan)} {k}: already done ({status}), skipping")
            log.append((k, status, 0.0))
            continue
        print(f"\n[sweep] {i}/{len(plan)} {k}: {desc}", flush=True)
        t0 = time.time()
        try:
            rc = subprocess.run([sys.executable, str(HERE / "bench.py"), *a], timeout=args.timeout_min * 60).returncode
            status = json.loads(res.read_text()).get("status") if res.exists() else f"exit {rc}"
        except subprocess.TimeoutExpired:
            status = "timeout"
            res.parent.mkdir(parents=True, exist_ok=True)
            res.write_text(json.dumps({"run_name": res.parent.name, "status": "timeout",
                                       "config": vars(parsed(a)), "error": f"killed after {args.timeout_min} min"}))
        log.append((k, status, time.time() - t0))

    print("\n[sweep] done")
    for k, status, dt in log:
        print(f"  {k:24s} {status:8s} {dt / 60:6.1f} min")
    subprocess.run([sys.executable, str(HERE / "summarize.py"), args.out])
    return 0


if __name__ == "__main__":
    sys.exit(main())
