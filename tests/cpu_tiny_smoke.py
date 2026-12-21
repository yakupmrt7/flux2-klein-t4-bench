"""CPU-only smoke test with a tiny random Flux2KleinPipeline (no GPU, ~1 min).

Checks bench.py end to end (distilled and CFG/base paths, int8, text-encoder truncation)
without downloading the real 16 GB model. Fully offline.

    python tests/cpu_tiny_smoke.py
"""

import copy
import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402


def tiny_tokenizer():
    """Byte-level BPE trained on a few strings, with a minimal Qwen-style chat template (offline)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    raw = Tokenizer(models.BPE())
    raw.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    raw.decoder = decoders.ByteLevel()
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    raw.train_from_iterator(bench.PROMPTS + ["a dog is dancing", "user assistant"],
                            trainers.BpeTrainer(vocab_size=400, special_tokens=specials,
                                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<|endoftext|>", eos_token="<|im_end|>")
    tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n"
                         "{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
    return tok


def build_tiny(path: Path, distilled: bool):
    from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, \
        Flux2Transformer2DModel
    from transformers import Qwen3Config, Qwen3ForCausalLM

    # Shapes follow diffusers' own Flux2KleinPipeline unit test.
    torch.manual_seed(0)
    transformer = Flux2Transformer2DModel(
        patch_size=1, in_channels=4, num_layers=1, num_single_layers=1, attention_head_dim=16,
        num_attention_heads=2, joint_attention_dim=16, timestep_guidance_channels=256,
        axes_dims_rope=[4, 4, 4, 4], guidance_embeds=False)
    te = Qwen3ForCausalLM(Qwen3Config(
        intermediate_size=16, hidden_size=16, num_hidden_layers=4, num_attention_heads=2,
        num_key_value_heads=2, vocab_size=151936, max_position_embeddings=512))
    tok = tiny_tokenizer()
    vae = AutoencoderKLFlux2(
        sample_size=32, in_channels=3, out_channels=3, down_block_types=("DownEncoderBlock2D",),
        up_block_types=("UpDecoderBlock2D",), block_out_channels=(4,), layers_per_block=1, latent_channels=1,
        norm_num_groups=1, use_quant_conv=False, use_post_quant_conv=False)
    pipe = Flux2KleinPipeline(scheduler=FlowMatchEulerDiscreteScheduler(), text_encoder=te, tokenizer=tok,
                              transformer=transformer, vae=vae, is_distilled=distilled)
    pipe.save_pretrained(path)
    return pipe


def check_truncation(pipe):
    from diffusers import Flux2KleinPipeline
    te = pipe.text_encoder
    kw = dict(tokenizer=pipe.tokenizer, prompt="a dog", max_sequence_length=32, hidden_states_layers=(1, 2))
    ref = Flux2KleinPipeline._get_qwen3_prompt_embeds(text_encoder=te, **kw)
    te2 = copy.deepcopy(te)
    kept = bench.truncate_text_encoder(te2, (1, 2))
    out = Flux2KleinPipeline._get_qwen3_prompt_embeds(text_encoder=te2, **kw)
    assert kept == 3, kept
    assert torch.equal(ref, out), (ref - out).abs().max()
    print("[test] truncation: output identical with 3/4 layers")


def check_int8_fp16():
    """Regression test: torchao's per-row int8 overflowed fp16 (NaN images on the T4 sweep)."""
    torch.manual_seed(0)
    lin = torch.nn.Linear(1024, 512, bias=True)
    torch.nn.init.normal_(lin.weight, std=0.02)
    lin = lin.half()
    x = (torch.randn(64, 1024) * 30).half()  # true outputs are only ~1e2, far from fp16's 65504
    ref = torch.nn.functional.linear(x.float(), lin.weight.float(), lin.bias.float())
    for mode in ("weight-only", "dynamic"):
        m = torch.nn.Sequential(copy.deepcopy(lin))
        bench.int8_quantize(m, mode)
        with torch.no_grad():
            y = m(x)
        err = ((y.float() - ref).norm() / ref.norm()).item()
        assert y.dtype == torch.float16 and torch.isfinite(y).all() and err < 0.03, (mode, err)
        print(f"[test] int8 {mode} in fp16: finite, rel err {err:.4f}")


def run(model_dir, out, *extra):
    argv = ["--model-id", str(model_dir), "--placement", "cpu", "--dtype", "fp32", "--resolution", "32",
            "--max-seq-len", "32", "--warmup", "1", "--runs", "3", "--num-prompts", "2", "--out", str(out), *extra]
    rc = bench.main(argv)
    name = bench.parse_args(argv).name
    res = json.loads((Path(out) / name / "result.json").read_text())
    assert res["status"] in ("ok", "flagged"), (res["status"], res.get("traceback"))
    assert len(res["runs"]) == 3 and set(res["summary"]) >= {"text_s", "denoise_s", "vae_s", "total_s"}
    assert len(res["images"]) == 2 and all(Path(p).exists() for p in res["images"].values())
    print(f"[test] {name}: rc={rc} status={res['status']}")
    return res


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        pipe = build_tiny(tmp / "tiny-distilled", distilled=True)
        build_tiny(tmp / "tiny-base", distilled=False)
        check_truncation(pipe)
        check_int8_fp16()
        run(tmp / "tiny-distilled", tmp / "results", "--steps", "2")
        run(tmp / "tiny-distilled", tmp / "results", "--steps", "2", "--te-truncate")
        run(tmp / "tiny-distilled", tmp / "results", "--steps", "2", "--int8", "all")
        res = run(tmp / "tiny-base", tmp / "results", "--variant", "base", "--steps", "3")
        assert res["config"]["guidance"] == 4.0
        # negative prompt is encoded for CFG, so text time should be non-trivial and quality has neg checked
        print("[test] all passed")


if __name__ == "__main__":
    main()
