# FLUX.2 [klein] 4B on 2x T4: inference benchmark

Benchmarks and optimizes text-to-image inference of
[FLUX.2 [klein] 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (step-distilled, 4 steps) and
[FLUX.2 [klein] base 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) (50 steps, CFG) with
Hugging Face diffusers' `Flux2KleinPipeline`, on Kaggle's free **2x NVIDIA T4** (Turing, 16 GB each).

## Why this is interesting on a T4

| Fact | Consequence |
|---|---|
| Text encoder is a full Qwen3-4B (8.05 GB in 16-bit), transformer 7.75 GB, VAE ~0.2 GB | ~16 GB of weights do **not** fit one T4 (~14.7 GiB usable). Default placement splits them across the two GPUs. |
| Turing (sm75) has fp16 tensor cores but no bf16/FP8 | Weights ship in bf16 and run in fp16 here, which risks overflow → NaN/black images. Every image is checked. |
| FlashAttention needs sm80+ | SDPA uses the memory-efficient kernel; the JSON records which SDPA backends work. |
| The pipeline only reads Qwen3 hidden layers 9, 18, 27 (of 36) | `--te-truncate` drops layers 28–36 and the LM head with identical output. |

## Run on Kaggle

1. Create a new Kaggle notebook. Then **File → Import Notebook** and upload `kaggle_run.ipynb` (or paste its cells in).
2. In the right panel set **Accelerator: GPU T4 x2** and **Internet: On**.
3. Private repo only: add a GitHub personal access token (read-only, this repo) under
   **Add-ons → Secrets** as `GITHUB_TOKEN` and attach it to the notebook. A public repo needs nothing.
4. Run all cells interactively, or use **Save Version → Save & Run All (Commit)** to run it headless.
   The notebook will:
   - clone this repo and `pip install -r requirements.txt` (Kaggle's torch is kept as is)
   - run a smoke test (distilled, 512², 2 steps)
   - run both baselines at 1024², fp16, split placement, 3 warm-ups + 10 timed runs:
     distilled at 4 steps / guidance 1.0, base at 50 steps / guidance 4.0
   - print a summary table and write `/kaggle/working/results.zip`
5. Download `results.zip` from the notebook's **Output** tab.

`kaggle_sweep.ipynb` works the same way and runs the optimization sweep from `sweep.py`: 12 configurations of the
distilled model, each in a fresh process. It takes about 1 to 1.5 hours and resumes if interrupted.

Model weights are cached in `/tmp/hf_cache` (~16 GB per variant) so they don't count against
`/kaggle/working`'s output limit. The models are Apache-2.0 and not gated, so no HF token is needed.
Expect the base baseline to take on the order of an hour; the distilled one takes minutes.

### Running your own configurations

In a notebook cell (after the install cell):

```bash
!python bench.py --variant distilled --steps 4 --resolution 1024 --placement split --dtype fp16
!python bench.py --variant distilled --compile regional                 # torch.compile the transformer blocks
!python bench.py --variant distilled --placement single --int8 te       # one GPU: int8 text encoder (~4 GB) + fp16 transformer
!python bench.py --variant distilled --placement offload                # one GPU: diffusers model CPU offload
!python bench.py --variant distilled --te-truncate --int8 transformer --int8-mode weight-only
!python bench.py --variant base --te-dtype bf16 --vae-dtype fp32        # fallback if fp16 produces NaN/black images
!python sweep.py --list                                                # the predefined optimization sweep
!python sweep.py --only compile int8-tr-wo-compile --out /kaggle/working/results
!python summarize.py /kaggle/working/results                            # table + speedup + PSNR vs baseline
```

## Results (Kaggle, 2x Tesla T4)

Environment: Python 3.13, torch 2.11.0+cu130, diffusers 0.43.0, transformers 5.27.1. Each T4 reports
14.56 GiB. SDPA runs the memory-efficient kernel, because FlashAttention and cuDNN attention are unavailable on sm75.
All runs use fp16, text encoder on cuda:1, transformer and VAE on cuda:0, 1024x1024, 3 warm-ups and 10 timed runs.

### Baselines

| Model | Steps | Text | Denoise | VAE | **Total (median)** | Total (p90) | Per step | Peak cuda:0 / cuda:1 |
|---|---|---|---|---|---|---|---|---|
| FLUX.2 klein 4B (distilled) | 4 | 0.29 s | 10.11 s | 0.91 s | **11.33 s** | 11.80 s | 2.53 s | 9.78 / 7.74 GiB |
| FLUX.2 klein base 4B | 50 (CFG 4.0) | 0.52 s | 246.97 s | 0.90 s | **248.41 s** | 248.91 s | 4.94 s | 9.78 / 7.74 GiB |

- **The transformer dominates.** One transformer pass at 1024² (4096 image tokens + 512 text tokens) takes about 2.5 s
  on a T4. The base model needs two passes per step because of CFG, so it runs at 4.94 s/step. Denoising is 89% of
  the distilled model's latency and 99% of the base model's.
- **Text encoding is cheap in time but expensive in memory.** It takes 0.3 s but holds 7.5 GiB on its own GPU.
- **fp16 is safe for this model.** No NaN or black images appeared in any run. The prompt embeddings peak at exactly
  16384, which comes from the chat-template token that every prompt shares, leaving 4x headroom below fp16's 65504 limit.
- **Run-to-run spread:** distilled runs varied ±5% (10.8 to 11.9 s), most likely from T4 clock throttling. Base runs
  stayed within 0.4%.

| Distilled, 4 steps | Base, 50 steps |
|---|---|
| ![distilled](docs/distilled_4step_1024.jpg) | ![base](docs/base_50step_1024.jpg) |

Prompts 0 to 4 with seeds 0 to 4 (see `PROMPTS` in `bench.py`), downscaled.

### Optimization sweep (distilled, 4 steps, 1024²)

Run `kaggle_sweep.ipynb` (or `python sweep.py --out results`). Results are pending and will be added here.
Speedup is measured against the fp16 split baseline, and PSNR compares each image with the baseline image for the same prompt and seed.

| Config | Total (median) | Speedup | PSNR vs fp16 | Peak cuda:0 / cuda:1 | Notes |
|---|---|---|---|---|---|
| baseline (split, fp16) | 11.33 s | 1.00x | reference | 9.78 / 7.74 GiB | |

## bench.py flags

| Flag | Default | Meaning |
|---|---|---|
| `--variant {distilled,base}` | distilled | `FLUX.2-klein-4B` or `FLUX.2-klein-base-4B` (`--model-id` overrides the repo/path) |
| `--steps`, `--guidance` | 4 / 1.0 (distilled), 50 / 4.0 (base) | Sampling steps and CFG scale (distilled ignores guidance) |
| `--resolution` or `--height`/`--width` | 1024 | Output size |
| `--seed` | 0 | Prompt *i* uses seed + *i*; noise is drawn on the CPU so it is identical on any GPU |
| `--dtype {fp16,bf16,fp32}` | fp16 | Default dtype; `--te-dtype`, `--transformer-dtype`, `--vae-dtype` override per component |
| `--placement` | split | `split`: text encoder on cuda:1, transformer + VAE on cuda:0. `single`: all on cuda:0 (needs `--int8 te` to fit). `offload`: model CPU offload on cuda:0 |
| `--compile {off,regional,full}` | off | `torch.compile` the transformer (`regional` = repeated blocks only, much faster to compile); `--compile-mode` sets the mode |
| `--int8 {none,te,transformer,all}` | none | torchao int8 quantization; `--int8-mode weight-only` (default) or `dynamic` (int8 activations, experimental on Turing) |
| `--te-truncate` | off | Run only the 28 Qwen3 layers the pipeline uses and skip the LM head |
| `--warmup`, `--runs` | 3, 10 | Warm-up and timed iterations (timed runs cycle through the prompts) |
| `--num-prompts` | 5 | How many of the 5 fixed prompts to use |
| `--smoke` | off | 512², 2 steps, 1 warm-up, 2 runs, 1 prompt |
| `--out`, `--name` | results, auto | Output directory and run name |

## What gets measured

Every stage is bracketed by `torch.cuda.synchronize()` on each GPU in use:

- **text**: Qwen3 encoding of the prompt (plus the empty negative prompt when CFG is on), including the copy
  of the embeddings from cuda:1 to cuda:0
- **denoise**: the whole sampling loop
- **vae**: VAE decode
- **post**: tensor → PIL on the CPU
- **total**: all of the above

Each run writes `results/<run-name>/result.json` with the full config, library versions, GPU names and
compute capability, SDPA backend availability, load time, warm-up times (the first one includes
`torch.compile` time), all per-iteration timings, median / p90 / mean / min / max per stage, ms per
denoising step, peak allocated and reserved memory per GPU, and per-prompt quality checks. One PNG per
prompt is saved next to it.

**Quality flags.** fp16 overflow is the main Turing risk. Each image records whether the prompt embeddings,
latents and decoded image are all finite, plus the image's mean, std and max. An image is flagged if
anything is NaN/inf or it is black or flat (max < 0.05 or std < 0.01). `embeds_absmax` above 3e4 is a
warning that the encoder is close to fp16's 65504 limit. `bench.py` exits with code 2 if any run is flagged.
OOM and other errors are written to the JSON (status `oom` / `error`) so sweeps keep going.

## Local test (no GPU)

`tests/cpu_tiny_smoke.py` builds a tiny random `Flux2KleinPipeline` and runs `bench.py` end to end on the CPU
(distilled and CFG paths, int8, and text-encoder truncation, which it checks for identical output). It needs no
downloads:

```bash
pip install torch -r requirements.txt
python tests/cpu_tiny_smoke.py
```

## Versions

`Flux2KleinPipeline` first shipped in diffusers 0.37.0. This repo pins diffusers 0.43.0, transformers 5.27.1,
accelerate 1.16.0, safetensors 0.8.0 and torchao 0.18.0 (Python ≥ 3.11, torch ≥ 2.6). torch itself is not pinned,
because the Kaggle image's CUDA build should be used as is.
