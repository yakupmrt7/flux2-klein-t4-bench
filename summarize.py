#!/usr/bin/env python
"""Collect every results/*/result.json into one Markdown table (stdout) and summary.csv.

    python summarize.py results
"""

import csv
import json
import sys
from pathlib import Path


def row(res: dict) -> dict:
    c, sm = res["config"], res.get("summary") or {}
    med = lambda k: sm.get(k, {}).get("median")  # noqa: E731
    p90 = lambda k: sm.get(k, {}).get("p90")  # noqa: E731
    peak = res.get("peak_memory") or {}
    return {
        "run": res["run_name"],
        "status": res["status"],
        "variant": c["variant"],
        "steps": c["steps"],
        "res": f"{c['width']}x{c['height']}",
        "placement": c["placement"],
        "dtype": c["dtype"],
        "compile": c["compile"],
        "int8": c["int8"] if c["int8"] == "none" else f"{c['int8']}/{c['int8_mode']}",
        "text_med_s": med("text_s"),
        "denoise_med_s": med("denoise_s"),
        "vae_med_s": med("vae_s"),
        "total_med_s": med("total_s"),
        "total_p90_s": p90("total_s"),
        "ms_per_step": sm.get("denoise_per_step_ms_median"),
        "first_warmup_s": (res.get("warmup_total_s") or [None])[0],
        **{f"peak_{d}_gib": v["allocated_gib"] for d, v in sorted(peak.items())},
    }


def fmt(v):
    return f"{v:.3f}" if isinstance(v, float) else ("" if v is None else str(v))


def main(root="results"):
    rows = [row(json.loads(p.read_text())) for p in sorted(Path(root).glob("*/result.json"))]
    if not rows:
        print(f"no results under {root}/")
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(fmt(r.get(c)) for c in cols) + " |")
    with open(Path(root) / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
