"""
FLUX.2-dev (black-forest-labs/FLUX.2-dev) adapter.

Multi-image conditioned generation via diffusers' `Flux2Pipeline`. FLUX.2
adds Kontext-style multi-reference image input directly into the main dev
model — ~32 B parameter rectified-flow transformer.

Verified flags from the HF model card (2026-04-29):
  • Pipeline class: `Flux2Pipeline`
  • Multi-image input: `image=[pil_img1, pil_img2, ...]`
  • Default `num_inference_steps=50`, `guidance_scale=4` for image-cond path
  • The card example shows `prompt_embeds=remote_text_encoder(prompt)` for
    a remote-encoder optimization. The local pipeline accepts plain
    `prompt=str` and runs its own bundled text encoder — that's what we
    use here. (If you OOM on the text encoder, switch to the remote
    encoder pattern from the model card.)

Hardware: ≥2× H100 80GB recommended. 32B in bf16 ≈ 64 GB just for weights;
device_map="balanced" shards across all visible GPUs via accelerate.

Adapter-level kwargs (set via --extra-kwargs):
    num_inference_steps : int.   default 50  (28 is a documented trade-off)
    guidance_scale      : float. default 4.0
    seed                : int.   default 42
    max_input_images    : int.   default 0    (0 = unlimited)
    target_max_side     : int.   default 1024 (resize input PILs)

This model is GATED on HuggingFace. First time you `hf download
black-forest-labs/FLUX.2-dev`, your token must belong to an account that
has accepted the FLUX Non-Commercial License at the model card page.
"""
from __future__ import annotations

from typing import Any

MODEL_INFO = {
    "name": "flux2-dev",
    "version": "black-forest-labs/FLUX.2-dev",
    "kind": "diffusion-multi-image-edit",
    "supports_context_images": True,
}


def load(device_map: str = "balanced",
         model_id: str = "black-forest-labs/FLUX.2-dev",
         **kwargs) -> Any:
    """Load Flux2Pipeline via from_pretrained.

    `device_map="balanced"` shards 32B across all visible GPUs. For a
    single-GPU run override CONDA_VISIBLE_DEVICES + pass device_map=None
    and call .to("cuda") afterwards (may OOM at 80 GB).
    """
    import torch
    from diffusers import Flux2Pipeline

    # The run_model.py orchestrator passes device_map="auto" by
    # default (works for transformers AutoModel etc.), but Flux2Pipeline
    # only accepts {"balanced", "cuda", "cpu"} — translate.
    if device_map == "auto":
        device_map = "balanced"

    if torch.cuda.is_available():
        torch_dtype = torch.bfloat16
    else:
        torch_dtype = torch.float32

    pipe = Flux2Pipeline.from_pretrained(
        model_id, torch_dtype=torch_dtype, device_map=device_map,
    )
    return {"pipe": pipe, "torch_dtype": str(torch_dtype),
            "model_id": model_id, "device_map": device_map}


def _resize_max_side(img, max_side: int):
    w, h = img.size
    long_side = max(w, h)
    if long_side <= max_side:
        return img
    scale = max_side / long_side
    return img.resize((max(1, int(w * scale)), max(1, int(h * scale))))


def generate(
    state,
    inputs: dict,
    sample_id: str = "",
    *,
    num_inference_steps: int = 50,
    guidance_scale: float = 4.0,
    seed: int = 42,
    max_input_images: int = 0,
    target_max_side: int = 1024,
    **_unused,
):
    import torch

    pipe = state["pipe"]

    instruction  = inputs["prompt"]
    sample_text  = inputs.get("sample_text")
    test_images  = inputs["test_images"]
    examples     = inputs["examples"]

    # Same image-ordering policy as Qwen-Edit / BAGEL / Emu3.5: example
    # input/output pairs first, then test inputs at the tail.
    ordered = []
    n_examples_kept = 0
    for ex in examples:
        if ex["input_images"] or ex["output_images"]:
            n_examples_kept += 1
        ordered.extend(ex["input_images"])
        ordered.extend(ex["output_images"])
    ordered.extend(test_images)

    n_total = len(ordered)
    if max_input_images and n_total > max_input_images:
        ordered = ordered[-max_input_images:]
        n_dropped = n_total - len(ordered)
    else:
        n_dropped = 0

    sized = [_resize_max_side(img, target_max_side) for img in ordered]

    final_prompt = instruction
    if sample_text:
        final_prompt = f"{instruction}\n\nTask description:\n{sample_text}"

    # Prefer the first available CUDA device for the generator (works with
    # device_map="balanced" because the input tensors land where the
    # pipeline's first stage expects them).
    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(int(seed))

    call_kwargs = dict(
        prompt=final_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )
    # Only pass `image=...` when we actually have inputs; pure-T2I path
    # is `image=None` (or omitted) and the pipeline degrades gracefully.
    if sized:
        call_kwargs["image"] = sized

    image = pipe(**call_kwargs).images[0]

    return image, {
        "seed": int(seed),
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "n_examples_present": n_examples_kept,
        "n_test_images_present": len(test_images),
        "n_input_images_available": n_total,
        "n_input_images_used": len(sized),
        "n_input_images_dropped": n_dropped,
        "max_input_images": max_input_images,
        "target_max_side": target_max_side,
        "resolution": f"{image.size[0]}x{image.size[1]}",
    }
