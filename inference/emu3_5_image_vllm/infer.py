"""
Emu3.5-Image vLLM-backed adapter (BAAI/Emu3.5-Image).

Emu3.5-Image served with vLLM 0.11.0 instead of HuggingFace transformers
(this is the backend used for all Emu3.5 results in the paper). The official repo
advertises ~4-5× end-to-end speedup with vLLM (third_party/Emu3.5/README,
"News" entry 2025-11-19).

Why this matters: with the transformers backend the 34B model uses
device_map="auto" which gives PIPELINE parallelism (only one of the 2
H100s computes at a time → ~40% per-GPU util, very slow autoregressive).
vLLM uses TENSOR parallelism — both GPUs compute every token.

Setup:
  • Distinct conda env: `emu3_5_image_vllm` (Python 3.12 + vllm 0.11.0).
  • After env create, must run `python third_party/Emu3.5/src/patch/apply.py`
    once — patches vllm's site-packages with Emu3.5-specific kernels for
    `<|image start|>`/`<|image token|>` decoding.
  • flash_attn 2.7.4.post1 prebuilt wheel for torch 2.8 + cu12 + py3.12.

Usage from main script:

    python inference/run_model.py --model emu3_5_image_vllm \\
        --run-name emu35_vllm_v1 \\
        --extra-kwargs '{"classifier_free_guidance":3.0,"max_new_tokens":5120,"max_input_images":3}'

Adapter-level kwargs (set via --extra-kwargs):
    classifier_free_guidance : float. default 3.0
    image_area               : int.   default 1048576
    max_new_tokens           : int.   default 5120
    seed                     : int.   default 42
    max_input_images         : int.   default 0
    tensor_parallel_size     : int.   default 2  (set ONCE at load(); cannot
                                                 change per-call)
    gpu_memory_utilization   : float. default 0.7

Mirrors third_party/Emu3.5/inference_vllm.py:78-115.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_EMU35_DIR = Path(__file__).resolve().parents[2] / "third_party" / "Emu3.5"
if str(_EMU35_DIR) not in sys.path:
    sys.path.insert(0, str(_EMU35_DIR))

MODEL_INFO = {
    "name": "emu3.5-image-vllm",
    "version": "BAAI/Emu3.5-Image",
    "kind": "unified-mllm-vllm",
    "supports_context_images": True,
}


def _load_cfg():
    """Same as the transformers adapter — load + patch the x2i config."""
    import importlib

    cfg_module_path = _EMU35_DIR / "configs" / "example_config_x2i.py"
    if not cfg_module_path.exists():
        raise FileNotFoundError(f"Emu3.5 config missing: {cfg_module_path}")

    sys.path.insert(0, str(_EMU35_DIR))
    cfg = importlib.import_module("configs.example_config_x2i")
    cfg.tokenizer_path = str(_EMU35_DIR / "src" / "tokenizer_emu3_ibq")
    cfg.prompts = []
    cfg.save_path = "/tmp/emu35_vllm_unused_save_path"
    cfg.streaming = False  # vllm path doesn't support streaming
    return cfg


def load(
    device_map: str = "auto",
    *,
    tensor_parallel_size: int = 2,
    gpu_memory_utilization: float = 0.7,
    seed: int = 6666,
    **kwargs,
) -> Any:
    """Load Emu3.5-Image via vllm.LLM + the VQ tokenizer.

    Mirrors third_party/Emu3.5/inference_vllm.py:131-142 (build_emu3p5_vllm).
    """
    from src.utils.model_utils import build_emu3p5_vllm

    cfg = _load_cfg()

    model, tokenizer, vq_model = build_emu3p5_vllm(
        cfg.model_path,
        cfg.tokenizer_path,
        cfg.vq_path,
        vq_type=cfg.vq_type,
        vq_device=cfg.vq_device,
        seed=seed,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    print(f"[emu3.5-image-vllm] loaded with tp={tensor_parallel_size}")

    cfg.special_token_ids = {
        k: tokenizer.encode(v)[0] for k, v in cfg.special_tokens.items()
    }

    return {
        "cfg": cfg,
        "model": model,
        "tokenizer": tokenizer,
        "vq_model": vq_model,
    }


def generate(
    state,
    inputs: dict,
    sample_id: str = "",
    *,
    classifier_free_guidance: float = 3.0,
    image_area: int = 1048576,
    max_new_tokens: int = 5120,
    seed: int = 42,
    max_input_images: int = 0,
    **_unused,
):
    """Generate a single image via vLLM. Mirrors inference_vllm.py:74-107."""
    import numpy as np
    import torch
    from src.utils.input_utils import build_image
    from src.utils.vllm_generation_utils import generate as _vllm_generate
    from src.utils.generation_utils import multimodal_decode

    cfg       = state["cfg"]
    model     = state["model"]
    tokenizer = state["tokenizer"]
    vq_model  = state["vq_model"]

    # Per-call cfg overrides — same caveat as transformers adapter (cfg
    # module is shared, so don't parallelize per-sample calls).
    cfg.classifier_free_guidance = classifier_free_guidance
    cfg.image_area = image_area
    cfg.sampling_params["max_new_tokens"] = max_new_tokens

    instruction  = inputs["prompt"]
    sample_text  = inputs.get("sample_text")
    test_images  = inputs["test_images"]
    examples     = inputs["examples"]

    # Same image-ordering policy as emu3_5_image transformers adapter.
    ordered_imgs: list = []
    n_examples_kept = 0
    for ex in examples:
        if ex["input_images"] or ex["output_images"]:
            n_examples_kept += 1
        ordered_imgs.extend(ex["input_images"])
        ordered_imgs.extend(ex["output_images"])
    ordered_imgs.extend(test_images)

    n_total_imgs = len(ordered_imgs)
    if max_input_images and n_total_imgs > max_input_images:
        ordered_imgs = ordered_imgs[-max_input_images:]
        n_dropped = n_total_imgs - len(ordered_imgs)
    else:
        n_dropped = 0

    if not ordered_imgs:
        raise RuntimeError(
            f"[{sample_id}] no input images available (all on-disk files missing)."
        )

    question = instruction
    if sample_text:
        question = f"{instruction}\n\nTask description:\n{sample_text}"

    prompt = cfg.template.format(question=question)
    image_str = "".join(
        build_image(img.convert("RGB"), cfg, tokenizer, vq_model)
        for img in ordered_imgs
    )
    prompt = prompt.replace("<|IMAGE|>", image_str)
    unc_prompt = cfg.unc_prompt.replace("<|IMAGE|>", image_str)

    input_ids = tokenizer.encode(prompt, return_tensors="pt", add_special_tokens=False)
    if input_ids[0, 0] != cfg.special_token_ids["BOS"]:
        bos = torch.tensor(
            [[cfg.special_token_ids["BOS"]]], dtype=input_ids.dtype,
        )
        input_ids = torch.cat([bos, input_ids], dim=1)

    unconditional_ids = tokenizer.encode(
        unc_prompt, return_tensors="pt", add_special_tokens=False
    )

    # vLLM `generate()` is a generator that yields one batch of token ids.
    last_tokens = None
    for result_tokens in _vllm_generate(cfg, model, tokenizer, input_ids, unconditional_ids):
        last_tokens = result_tokens

    if last_tokens is None:
        raise RuntimeError(f"[{sample_id}] vllm generate yielded no tokens")

    decoded = tokenizer.decode(last_tokens, skip_special_tokens=False)
    mm_out = multimodal_decode(decoded, tokenizer, vq_model)
    image = next((p for k, p in mm_out if k == "image"), None)
    if image is None:
        raise RuntimeError(f"[{sample_id}] vLLM returned no image in mm_out")

    return image, {
        "seed": int(seed),
        "classifier_free_guidance": classifier_free_guidance,
        "image_area": image_area,
        "max_new_tokens": max_new_tokens,
        "n_examples_present": n_examples_kept,
        "n_test_images_present": len(test_images),
        "n_input_images_available": n_total_imgs,
        "n_input_images_used": len(ordered_imgs),
        "n_input_images_dropped": n_dropped,
        "max_input_images": max_input_images,
        "resolution": f"{image.size[0]}x{image.size[1]}",
        "backend": "vllm",
    }
