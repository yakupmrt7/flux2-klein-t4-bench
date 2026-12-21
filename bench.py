#!/usr/bin/env python
"""Benchmark FLUX.2 [klein] 4B inference with diffusers' Flux2KleinPipeline.

Built for Kaggle's 2x NVIDIA T4 (Turing, sm75: fp16 tensor cores, no native bf16/FP8),
but runs on any CUDA box (and on CPU for the tiny-model smoke test).

Each invocation writes one JSON (config, library versions, GPUs, per-iteration timings,
summary stats, peak memory, quality flags) plus one PNG per prompt into
<out>/<run-name>/.

Stages are timed separately, each bracketed by torch.cuda.synchronize() on every GPU in use:
  text   : Qwen3 prompt encoding (+ the empty negative prompt when CFG is on) and the copy
           of the embeddings to the transformer's GPU
  denoise: the full sampling loop (latent prep, scheduler, all transformer passes)
  vae    : VAE decode of the final latents
  post   : tensor -> PIL conversion on the CPU
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import platform
import statistics
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

# Reduce fragmentation on 16 GB cards. Must be set before CUDA initialises.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

VARIANTS = {
    # name: (repo id, default steps, default guidance)
    "distilled": ("black-forest-labs/FLUX.2-klein-4B", 4, 1.0),
    "base": ("black-forest-labs/FLUX.2-klein-base-4B", 50, 4.0),
}

# Five fixed prompts; prompt i uses seed (--seed + i).
PROMPTS = [
    "A red fox sitting in a snowy birch forest at dawn, soft golden light, shallow depth of field, photorealistic",
    "A cozy coffee shop interior with a chalkboard menu that reads 'FLUX ON T4', warm lighting, 35mm photo",
    "An isometric illustration of a tiny floating island city with waterfalls and airships, vibrant colors",
    "Close-up portrait of an elderly fisherman with a weathered face and a knitted wool cap, overcast light",
    "A bowl of ramen on a wooden table, steam rising, chopsticks resting on the bowl, top-down food photography",
]

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("model")
    g.add_argument("--variant", choices=sorted(VARIANTS), default="distilled",
                   help="distilled = FLUX.2-klein-4B (4 steps), base = FLUX.2-klein-base-4B (50 steps, CFG)")
    g.add_argument("--model-id", default=None, help="Override the HF repo id or a local path")
    g.add_argument("--steps", type=int, default=None, help="Default: 4 (distilled) / 50 (base)")
    g.add_argument("--guidance", type=float, default=None, help="Default: 1.0 (distilled) / 4.0 (base)")
    g.add_argument("--height", type=int, default=1024)
    g.add_argument("--width", type=int, default=1024)
    g.add_argument("--resolution", type=int, default=None, help="Shorthand: sets both height and width")
    g.add_argument("--seed", type=int, default=0, help="Prompt i uses seed + i")
    g.add_argument("--max-seq-len", type=int, default=512, help="Text tokens (the pipeline default is 512)")

    g = p.add_argument_group("precision / placement")
    g.add_argument("--dtype", choices=sorted(DTYPES), default="fp16", help="Default dtype for every component")
    g.add_argument("--te-dtype", choices=sorted(DTYPES), default=None, help="Override for the text encoder")
    g.add_argument("--transformer-dtype", choices=sorted(DTYPES), default=None, help="Override for the transformer")
    g.add_argument("--vae-dtype", choices=sorted(DTYPES), default=None, help="Override for the VAE")
    g.add_argument("--placement", choices=["split", "single", "offload", "cpu"], default="split",
                   help="split: text encoder on cuda:1, transformer+VAE on cuda:0 (needs 2 GPUs). "
                        "single: everything resident on cuda:0 (fp16 does NOT fit a 16 GB T4 unless the text "
                        "encoder is int8). offload: diffusers enable_model_cpu_offload on cuda:0. "
                        "cpu: tests only.")

    g = p.add_argument_group("optimizations")
    g.add_argument("--compile", choices=["off", "regional", "full"], default="off",
                   help="torch.compile the transformer. regional = compile_repeated_blocks (fast compile)")
    g.add_argument("--compile-mode", default="default",
                   help="torch.compile mode, e.g. default, max-autotune-no-cudagraphs")
    g.add_argument("--int8", choices=["none", "te", "transformer", "all"], default="none",
                   help="torchao int8 quantization of the chosen component(s)")
    g.add_argument("--int8-mode", choices=["weight-only", "dynamic"], default="weight-only",
                   help="weight-only = Int8WeightOnlyConfig; dynamic = Int8DynamicActivationInt8WeightConfig "
                        "(int8 matmuls, experimental on Turing)")
    g.add_argument("--te-truncate", action="store_true",
                   help="Drop the Qwen3 layers after the deepest hidden state the pipeline reads (27 of 36) "
                        "and skip the LM head. Output-identical; saves text-encoder time and memory.")

    g = p.add_argument_group("protocol / output")
    g.add_argument("--warmup", type=int, default=3)
    g.add_argument("--runs", type=int, default=10, help="Timed runs, cycling through the prompts")
    g.add_argument("--num-prompts", type=int, default=len(PROMPTS), choices=range(1, len(PROMPTS) + 1))
    g.add_argument("--out", default="results")
    g.add_argument("--name", default=None, help="Run directory name (default: derived from the config)")
    g.add_argument("--smoke", action="store_true",
                   help="Quick check: 512x512, 2 steps, 1 warm-up, 2 runs, 1 prompt (explicit flags still win)")
    g.add_argument("--no-images", action="store_true", help="Don't save PNGs")

    args = p.parse_args(argv)

    if args.smoke:
        explicit = {a.split("=")[0] for a in (argv if argv is not None else sys.argv[1:]) if a.startswith("--")}
        for flag, attr, val in [("--resolution", "resolution", 512), ("--steps", "steps", 2),
                                ("--warmup", "warmup", 1), ("--runs", "runs", 2), ("--num-prompts", "num_prompts", 1)]:
            if flag not in explicit:
                setattr(args, attr, val)
    if args.resolution:
        args.height = args.width = args.resolution
    repo, steps, guidance = VARIANTS[args.variant]
    args.model_id = args.model_id or repo
    args.steps = args.steps if args.steps is not None else steps
    args.guidance = args.guidance if args.guidance is not None else guidance
    args.te_dtype = args.te_dtype or args.dtype
    args.transformer_dtype = args.transformer_dtype or args.dtype
    args.vae_dtype = args.vae_dtype or args.dtype
    if args.name is None:
        parts = [args.variant, f"{args.steps}st", f"{args.width}x{args.height}", args.placement, args.dtype]
        if args.te_dtype != args.dtype:
            parts.append(f"te-{args.te_dtype}")
        if args.vae_dtype != args.dtype:
            parts.append(f"vae-{args.vae_dtype}")
        if args.compile != "off":
            parts.append(f"compile-{args.compile}")
            if args.compile_mode != "default":
                parts.append(args.compile_mode)
        if args.int8 != "none":
            parts.append(f"int8-{args.int8}-{args.int8_mode}")
        if args.te_truncate:
            parts.append("tetrunc")
        if args.smoke:
            parts.append("smoke")
        args.name = "_".join(parts)
    return args


# --------------------------------------------------------------------------------------
# Environment info
# --------------------------------------------------------------------------------------
def _version(mod: str) -> str | None:
    try:
        from importlib.metadata import version
        return version(mod)
    except Exception:
        return None


def environment_info() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "libraries": {m: _version(m) for m in
                      ["diffusers", "transformers", "accelerate", "safetensors", "torchao", "triton",
                       "huggingface-hub", "tokenizers"]},
        "gpus": [],
    }
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            info["gpus"].append({
                "index": i, "name": prop.name, "capability": f"{prop.major}.{prop.minor}",
                "total_memory_gib": round(prop.total_memory / 2**30, 2),
            })
        info["sdpa_backends"] = probe_sdpa_backends()
    return info


def probe_sdpa_backends() -> dict:
    """Which SDPA kernels actually run on cuda:0 in fp16 (flash needs sm80+, so not on a T4)."""
    from torch.nn.attention import SDPBackend, sdpa_kernel
    q = torch.randn(1, 4, 256, 128, device="cuda:0", dtype=torch.float16)
    out = {}
    for name, backend in [("flash", SDPBackend.FLASH_ATTENTION), ("mem_efficient", SDPBackend.EFFICIENT_ATTENTION),
                          ("cudnn", SDPBackend.CUDNN_ATTENTION), ("math", SDPBackend.MATH)]:
        try:
            with sdpa_kernel([backend]):
                torch.nn.functional.scaled_dot_product_attention(q, q, q)
            torch.cuda.synchronize(0)
            out[name] = True
        except Exception:
            out[name] = False
    return out


# --------------------------------------------------------------------------------------
# Model setup
# --------------------------------------------------------------------------------------
@dataclass
class Setup:
    pipe: object                 # full pipeline (used for offload mode)
    den_pipe: object             # pipeline view without the text encoder (execution device = transformer's)
    te_device: torch.device
    main_device: torch.device
    devices: list = field(default_factory=list)  # CUDA device indices in use
    out_layers: tuple = (9, 18, 27)               # Qwen3 hidden states the pipeline stacks
    notes: list = field(default_factory=list)


def sync(devices):
    for d in devices:
        torch.cuda.synchronize(d)


def truncate_text_encoder(te, out_layers) -> int:
    """Keep only the decoder layers needed for hidden_states[max(out_layers)].

    hidden_states[0] is the embedding output and hidden_states[k] the output of layer k; the last entry
    is the final-norm output. Keeping max(out_layers)+1 layers leaves every requested index a raw layer
    output, exactly as in the full model.
    """
    keep = max(out_layers) + 1
    n = len(te.model.layers)
    if keep >= n:
        return n
    te.model.layers = te.model.layers[:keep]
    te.config.num_hidden_layers = keep
    if getattr(te.config, "layer_types", None):
        te.config.layer_types = te.config.layer_types[:keep]
    # The pipeline ignores the logits; skip the 151k-vocab projection.
    te.lm_head = torch.nn.Identity()
    return keep


INT8_GROUP = 128


class Fp32IO(torch.nn.Module):
    """Runs the wrapped (int8) Linear with fp32 input/output and casts back to the caller's dtype."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return self.inner(x.float()).to(x.dtype)


def int8_quantize(module, mode: str):
    """torchao int8 quantization that is safe in fp16 (T4 has no bf16).

    torchao's per-row int8 kernels overflow fp16 even when the true output is small:
      * weight-only computes (x @ W_int8) and only then multiplies by the weight scale, so the
        intermediate is ~127/max|w| (often >1000x) larger than the result;
      * dynamic casts the int32 matmul result to the output dtype before applying the weight scale.
    In bf16 (what torchao is tuned for) this is harmless; in fp16 it gives inf/NaN images.

    weight-only: per-group scales (group 128). torchao then dequantizes the weight to fp16 first
                 and does a normal fp16 matmul, so nothing is ever scaled up.
    dynamic:     torchao int8 x int8 matmul (int8 tensor cores), but each quantized Linear gets
                 fp32 input/output so the rescale happens in fp32; the result is cast back to fp16.
    """
    from torchao.quantization import Int8DynamicActivationInt8WeightConfig, Int8WeightOnlyConfig, quantize_
    from torchao.quantization.granularity import PerGroup

    def eligible(m, fqn=""):
        # int8 matmul wants dims that are multiples of 8; per-group needs in_features % 128 == 0
        return (isinstance(m, torch.nn.Linear) and m.in_features % INT8_GROUP == 0
                and m.out_features % 8 == 0)

    if mode == "weight-only":
        quantize_(module, Int8WeightOnlyConfig(granularity=PerGroup(INT8_GROUP)), filter_fn=eligible)
    else:
        names = [n for n, m in module.named_modules() if eligible(m)]
        quantize_(module, Int8DynamicActivationInt8WeightConfig(), filter_fn=eligible)
        for name in names:
            parent_name, _, child = name.rpartition(".")
            parent = module.get_submodule(parent_name) if parent_name else module
            setattr(parent, child, Fp32IO(getattr(parent, child)))
    return module


def load(args) -> Setup:
    from diffusers import AutoencoderKLFlux2, Flux2KleinPipeline, Flux2Transformer2DModel
    from transformers import Qwen3ForCausalLM

    notes = []
    # Load everything on the CPU first, then place (and optionally quantize) one component at a time.
    te = Qwen3ForCausalLM.from_pretrained(args.model_id, subfolder="text_encoder", dtype=DTYPES[args.te_dtype])
    transformer = Flux2Transformer2DModel.from_pretrained(args.model_id, subfolder="transformer",
                                                          torch_dtype=DTYPES[args.transformer_dtype])
    vae = AutoencoderKLFlux2.from_pretrained(args.model_id, subfolder="vae", torch_dtype=DTYPES[args.vae_dtype])
    # The real model reads layers (9, 18, 27); tiny test models just use their last layer.
    out_layers = (9, 18, 27) if len(te.model.layers) > 27 else (len(te.model.layers) - 1,)
    if args.te_truncate:
        kept = truncate_text_encoder(te, out_layers)
        notes.append(f"text encoder truncated to {kept} layers, lm_head skipped")
    te.eval(); transformer.eval(); vae.eval()

    pipe = Flux2KleinPipeline.from_pretrained(args.model_id, text_encoder=te, transformer=transformer, vae=vae)
    pipe.set_progress_bar_config(disable=True)

    q_te = args.int8 in ("te", "all")
    q_tr = args.int8 in ("transformer", "all")

    if args.placement == "cpu":
        te_dev = main = torch.device("cpu")
        devices = []
        if q_te: int8_quantize(te, args.int8_mode)
        if q_tr: int8_quantize(transformer, args.int8_mode)
    elif args.placement == "offload":
        te_dev = main = torch.device("cuda:0")
        devices = [0]
        if q_te: int8_quantize(te, args.int8_mode)
        if q_tr: int8_quantize(transformer, args.int8_mode)
        pipe.enable_model_cpu_offload(gpu_id=0)
        notes.append("model CPU offload: text encoder and transformer swap over PCIe every image")
    else:
        if args.placement == "split":
            if torch.cuda.device_count() < 2:
                raise SystemExit("--placement split needs 2 GPUs (Kaggle: choose 'GPU T4 x2' as accelerator)")
            te_dev, main, devices = torch.device("cuda:1"), torch.device("cuda:0"), [0, 1]
        else:
            te_dev = main = torch.device("cuda:0")
            devices = [0]
        # Quantize on the GPU (fast), one component at a time, so 'single + int8 te' never holds
        # both fp16 models on cuda:0 at once.
        te.to(te_dev)
        if q_te:
            int8_quantize(te, args.int8_mode)
        gc.collect(); torch.cuda.empty_cache()
        transformer.to(main)
        if q_tr:
            int8_quantize(transformer, args.int8_mode)
        vae.to(main)
        gc.collect(); torch.cuda.empty_cache()

    if args.compile != "off":
        kw = dict(mode=args.compile_mode, fullgraph=True, dynamic=False)
        if args.compile == "regional":
            transformer.compile_repeated_blocks(**kw)
        else:
            transformer.compile(**{**kw, "fullgraph": False})
        notes.append(f"transformer compiled ({args.compile}, mode={args.compile_mode}); "
                     "first warm-up includes compile time")

    if args.placement == "offload":
        den_pipe = pipe
    else:
        den_pipe = Flux2KleinPipeline(scheduler=pipe.scheduler, text_encoder=None, tokenizer=None,
                                      transformer=transformer, vae=vae, is_distilled=pipe.config.is_distilled)
        den_pipe.set_progress_bar_config(disable=True)
    return Setup(pipe, den_pipe, te_dev, main, devices, out_layers, notes)


# --------------------------------------------------------------------------------------
# One timed generation
# --------------------------------------------------------------------------------------
def encode(s: Setup, args, prompt: str):
    from diffusers import Flux2KleinPipeline
    cfg = args.guidance > 1 and not s.pipe.config.is_distilled
    if args.placement == "offload":  # let the offload hooks move the text encoder
        kw = dict(device=s.main_device, max_sequence_length=args.max_seq_len, text_encoder_out_layers=s.out_layers)
        emb, _ = s.pipe.encode_prompt(prompt, **kw)
        neg = s.pipe.encode_prompt("", **kw)[0] if cfg else None
        return emb, neg
    # Runs on the text encoder's GPU; the result lands on the transformer's GPU (device=main).
    kw = dict(text_encoder=s.pipe.text_encoder, tokenizer=s.pipe.tokenizer, device=s.main_device,
              max_sequence_length=args.max_seq_len, hidden_states_layers=s.out_layers)
    emb = Flux2KleinPipeline._get_qwen3_prompt_embeds(prompt=prompt, **kw)
    neg = Flux2KleinPipeline._get_qwen3_prompt_embeds(prompt="", **kw) if cfg else None
    return emb, neg


@torch.inference_mode()
def generate(s: Setup, args, prompt: str, seed: int) -> tuple[dict, dict, object]:
    t = {}
    gen = torch.Generator("cpu").manual_seed(seed)  # CPU noise -> identical latents on any GPU

    sync(s.devices); t0 = time.perf_counter()
    emb, neg = encode(s, args, prompt)
    sync(s.devices); t1 = time.perf_counter()
    latents = s.den_pipe(prompt_embeds=emb, negative_prompt_embeds=neg, height=args.height, width=args.width,
                         num_inference_steps=args.steps, guidance_scale=args.guidance, generator=gen,
                         max_sequence_length=args.max_seq_len, output_type="latent").images
    sync(s.devices); t2 = time.perf_counter()
    vae = s.den_pipe.vae
    image = vae.decode(latents.to(vae.dtype), return_dict=False)[0]
    sync(s.devices); t3 = time.perf_counter()
    pil = s.den_pipe.image_processor.postprocess(image, output_type="pil")[0]
    t4 = time.perf_counter()

    t.update(text_s=t1 - t0, denoise_s=t2 - t1, vae_s=t3 - t2, post_s=t4 - t3, total_s=t4 - t0)
    q = quality_check(emb, neg, latents, image)
    return t, q, pil


def quality_check(emb, neg, latents, image) -> dict:
    """fp16 failure detection, done outside the timed region."""
    def finite(x):
        return bool(torch.isfinite(x).all().item()) if x is not None else True
    img = (image.float() / 2 + 0.5).clamp(0, 1)  # VAE output is in [-1, 1]
    q = {
        "embeds_finite": finite(emb) and finite(neg),
        "embeds_absmax": float(emb.float().abs().max().item()),
        "latents_finite": finite(latents),
        "image_finite": finite(image),
        "image_mean": float(img.mean().item()),
        "image_std": float(img.std().item()),
        "image_max": float(img.max().item()),
    }
    q["nan"] = not (q["embeds_finite"] and q["latents_finite"] and q["image_finite"])
    # Black (or flat) frame: what an fp16 overflow usually looks like once NaNs are clamped away.
    q["black"] = q["image_max"] < 0.05 or q["image_std"] < 0.01
    q["fp16_headroom_warning"] = q["embeds_absmax"] > 3e4  # within ~2x of fp16 max (65504)
    q["flagged"] = q["nan"] or q["black"]
    return q


# --------------------------------------------------------------------------------------
# Stats / main
# --------------------------------------------------------------------------------------
def pct(xs, p):
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * p / 100
    f = int(k); c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)


def summarize(records):
    out = {}
    for key in ["text_s", "denoise_s", "vae_s", "post_s", "total_s"]:
        xs = [r[key] for r in records]
        out[key] = {"median": statistics.median(xs), "p90": pct(xs, 90), "mean": statistics.fmean(xs),
                    "min": min(xs), "max": max(xs)}
    return out


def memory_snapshot(devices, peak=True):
    return {f"cuda:{d}": {
        "allocated_gib": round((torch.cuda.max_memory_allocated(d) if peak else torch.cuda.memory_allocated(d)) / 2**30, 3),
        "reserved_gib": round((torch.cuda.max_memory_reserved(d) if peak else torch.cuda.memory_reserved(d)) / 2**30, 3),
    } for d in devices}


def main(argv=None) -> int:
    args = parse_args(argv)
    run_dir = Path(args.out) / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_name": args.name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": vars(args),
        "env": environment_info(),
        "status": "running",
    }
    path = run_dir / "result.json"

    def dump():
        path.write_text(json.dumps(result, indent=2, default=str))

    print(f"[bench] {args.name}")
    try:
        t0 = time.perf_counter()
        s = load(args)
        result["load_s"] = time.perf_counter() - t0
        result["notes"] = s.notes
        if s.devices:
            result["memory_after_load"] = memory_snapshot(s.devices, peak=False)
        print(f"[bench] loaded in {result['load_s']:.1f}s; memory {result.get('memory_after_load')}")

        prompts = PROMPTS[: args.num_prompts]
        warm = []
        for i in range(args.warmup):
            tm, _, _ = generate(s, args, prompts[0], args.seed)
            warm.append(tm["total_s"])
            print(f"[bench] warm-up {i + 1}/{args.warmup}: {tm['total_s']:.2f}s")
        result["warmup_total_s"] = warm

        for d in s.devices:
            torch.cuda.reset_peak_memory_stats(d)
        records, quality, saved = [], {}, {}
        for i in range(args.runs):
            pi = i % len(prompts)
            seed = args.seed + pi
            tm, q, pil = generate(s, args, prompts[pi], seed)
            records.append({"run": i, "prompt_idx": pi, "seed": seed, **tm, "flagged": q["flagged"]})
            if pi not in quality:
                quality[pi] = {"prompt": prompts[pi], "seed": seed, **q}
                if not args.no_images:
                    img_path = run_dir / f"prompt{pi}_seed{seed}.png"
                    pil.save(img_path)
                    saved[pi] = str(img_path)
            flag = "  <-- FLAGGED (NaN/black)" if q["flagged"] else ""
            print(f"[bench] run {i + 1}/{args.runs} p{pi}: total {tm['total_s']:.2f}s "
                  f"(text {tm['text_s']:.2f} / denoise {tm['denoise_s']:.2f} / vae {tm['vae_s']:.2f}){flag}")

        result["runs"] = records
        result["summary"] = summarize(records)
        result["summary"]["denoise_per_step_ms_median"] = 1000 * result["summary"]["denoise_s"]["median"] / args.steps
        result["peak_memory"] = memory_snapshot(s.devices) if s.devices else {}
        result["quality"] = quality
        result["images"] = saved
        result["flagged_any"] = any(r["flagged"] for r in records)
        result["status"] = "flagged" if result["flagged_any"] else "ok"
    except torch.OutOfMemoryError as e:
        result["status"] = "oom"
        result["error"] = str(e).splitlines()[0]
        result["hint"] = ("Text encoder (8 GB) + transformer (7.75 GB) don't fit one 16 GB T4 in fp16. "
                          "Use --placement split, --placement offload, or --int8 te.")
    except Exception as e:  # keep sweeps going; the JSON records what broke
        result["status"] = "error"
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
    dump()

    sm = result.get("summary")
    if sm:
        print(f"[bench] median total {sm['total_s']['median']:.2f}s  p90 {sm['total_s']['p90']:.2f}s  | "
              f"text {sm['text_s']['median']:.3f}  denoise {sm['denoise_s']['median']:.2f}  "
              f"vae {sm['vae_s']['median']:.3f}  | peak {result['peak_memory']}")
    print(f"[bench] status={result['status']} -> {path}")
    if result["status"] in ("oom", "error"):
        print(result.get("traceback") or result.get("error"), file=sys.stderr)
        return 1
    return 2 if result["status"] == "flagged" else 0


if __name__ == "__main__":
    sys.exit(main())
