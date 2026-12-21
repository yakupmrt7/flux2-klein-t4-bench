#!/usr/bin/env python
"""Collect every <results>/*/result.json into one table: Markdown on stdout and in summary.md,
plus summary.csv.

Each run is compared with its reference: the run with the same variant, steps and resolution and no
optimizations (split placement, fp16 everywhere, no compile, no int8, no truncation). The table shows
the speedup of the median total latency and the mean PSNR of the run's images against the reference's
images for the same prompt and seed (inf = pixel-identical; above ~35 dB is visually indistinguishable).

    python summarize.py results
"""

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def is_reference(c: dict) -> bool:
    return (c.get("placement") == "split" and c.get("compile") == "off" and c.get("int8") == "none"
            and not c.get("te_truncate") and not c.get("smoke")
            and {c.get("dtype"), c.get("te_dtype"), c.get("transformer_dtype"), c.get("vae_dtype")} == {"fp16"})


def group(c: dict):
    return c.get("variant"), c.get("steps"), c.get("width"), c.get("height")


def psnr(a: Path, b: Path) -> float:
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
    if x.shape != y.shape:
        return float("nan")
    mse = np.mean((x - y) ** 2)
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


def row(res: dict, ref: dict | None) -> dict:
    c, sm = res.get("config", {}), res.get("summary") or {}
    med = lambda k: sm.get(k, {}).get("median")  # noqa: E731
    peak = res.get("peak_memory") or {}
    opts = []
    if c.get("te_truncate"):
        opts.append("te-trunc")
    if c.get("int8", "none") != "none":
        opts.append(f"int8-{c['int8']}({'wo' if c.get('int8_mode') == 'weight-only' else 'dyn'})")
    if c.get("compile", "off") != "off":
        mode = c.get("compile_mode", "default")
        opts.append(f"compile-{c['compile']}" + ("" if mode == "default" else f"({mode})"))
    for comp in ("te", "transformer", "vae"):
        if c.get(f"{comp}_dtype") not in (None, c.get("dtype")):
            opts.append(f"{comp}-{c[f'{comp}_dtype']}")

    r = {
        "run": res.get("run_name"),
        "status": res.get("status"),
        "variant": c.get("variant"),
        "steps": c.get("steps"),
        "res": f"{c.get('width')}x{c.get('height')}",
        "placement": c.get("placement"),
        "dtype": c.get("dtype"),
        "opts": " ".join(opts) or "-",
        "text_med_s": med("text_s"),
        "denoise_med_s": med("denoise_s"),
        "vae_med_s": med("vae_s"),
        "total_med_s": med("total_s"),
        "total_p90_s": sm.get("total_s", {}).get("p90"),
        "speedup": None,
        "psnr_db": None,
        "first_warmup_s": (res.get("warmup_total_s") or [None])[0],
        "peak_cuda0_gib": peak.get("cuda:0", {}).get("allocated_gib"),
        "peak_cuda1_gib": peak.get("cuda:1", {}).get("allocated_gib"),
        "flagged": res.get("flagged_any"),
    }
    if ref is not None and ref is not res and med("total_s"):
        r["speedup"] = ref["summary"]["total_s"]["median"] / med("total_s")
        pairs = [(Path(p), Path(ref["images"][k])) for k, p in (res.get("images") or {}).items()
                 if k in (ref.get("images") or {})]
        vals = [psnr(a, b) for a, b in pairs if a.exists() and b.exists()]
        if vals:
            r["psnr_db"] = float(np.mean(vals))
    elif ref is res:
        r["speedup"], r["psnr_db"] = 1.0, float("inf")
    return r


def fmt(v):
    if isinstance(v, float):
        return "inf" if math.isinf(v) else ("" if math.isnan(v) else f"{v:.2f}")
    return "" if v is None else str(v)


def main(root="results"):
    root = Path(root)
    results = []
    for p in sorted(root.glob("*/result.json")):
        res = json.loads(p.read_text())
        # image paths were written relative to wherever bench.py ran; re-anchor them on this folder
        res["images"] = {k: str(p.parent / Path(v).name) for k, v in (res.get("images") or {}).items()}
        results.append(res)
    if not results:
        print(f"no results under {root}/")
        return
    refs = {group(r["config"]): r for r in results
            if r.get("status") == "ok" and is_reference(r.get("config", {}))}
    rows = [row(r, refs.get(group(r.get("config", {})))) for r in results]
    rows.sort(key=lambda r: (str(r["variant"]), str(r["res"]), r["total_med_s"] or float("inf")))

    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in cols) + " |" for r in rows]
    md = "\n".join(lines)
    print(md)
    (root / "summary.md").write_text(md + "\n")
    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(*sys.argv[1:])
