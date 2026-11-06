"""
Qwen-Image-Edit-2509 (Qwen/Qwen-Image-Edit-2509) adapter.

Multi-image conditioned generation via QwenImageEditPlusPipeline (diffusers).
Accepts up to 3 input images per the official docs ("optimal 1-3 images").

Input strategy (matching evaluation_code/run_full_gemini.py order):
    examples[0].input_images, examples[0].output_images,
    examples[1].input_images, examples[1].output_images, ...
    test_images

If the total > 3, drop from the FRONT (oldest demo first), keeping the
test images at the tail. Qwen-Edit weights tail tokens more heavily; keeping
test inputs at the end lines up with the model's attention bias.

If example image files are missing on disk, `build_bench_inputs` returns
empty input_images / output_images lists for those examples; we silently
skip them — same behaviour as the Gemini adapter.

Adapter-level kwargs (all optional, set via --extra-kwargs JSON):
    num_inference_steps : int.   default 40
    guidance_scale      : float. default 1.0   (Edit-2509 docs: 1.0 is optimal)
    negative_prompt     : str.   default " "
    seed                : int.   default 42
    max_input_images    : int.   default 3     (model's optimal cap)
    target_max_side     : int.   default 1024  (resize input images to fit)

Verified against https://huggingface.co/Qwen/Qwen-Image-Edit-2509 — 2026-04-28.
"""
from __future__ import annotations

from typing import Any

MODEL_INFO = {
    "name": "qwen-image-edit-2509",
    "version": "Qwen/Qwen-Image-Edit-2509",
    "kind": "diffusion-edit-multi-image",
    "supports_context_images": True,
}


def load(device_map: str = "auto", model_id: str = "Qwen/Qwen-Image-Edit-2509",
         **kwargs) -> Any:
    import torch
    from diffusers import QwenImageEditPlusPipeline

    if torch.cuda.is_available():
        torch_dtype = torch.bfloat16
        device = "cuda"
    else:
        torch_dtype = torch.float32
        device = "cpu"

    pipe = QwenImageEditPlusPipeline.from_pretrained(model_id, torch_dtype=torch_dtype)
    pipe = pipe.to(device)
    return {"pipe": pipe, "device": device, "torch_dtype": str(torch_dtype),
            "model_id": model_id}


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
    num_inference_steps: int = 40,
    guidance_scale: float = 1.0,
    negative_prompt: str = " ",
    seed: int = 42,
    max_input_images: int = 3,
    target_max_side: int = 1024,
    **_unused,
):
    import torch

    pipe = state["pipe"]
    device = state["device"]

    instruction  = inputs["prompt"]
    sample_text  = inputs.get("sample_text")
    test_images  = inputs["test_images"]
    examples     = inputs["examples"]

    # Collect ordered images: examples (in then out, per example) → test
    # inputs at the end. This matches the Gemini script's content order.
    ordered = []
    n_examples_kept = 0
    for ex in examples:
        if ex["input_images"] or ex["output_images"]:
            n_examples_kept += 1
        ordered.extend(ex["input_images"])
        ordered.extend(ex["output_images"])
    ordered.extend(test_images)

    n_available = len(ordered)
    if n_available == 0:
        raise RuntimeError(
            f"[{sample_id}] no input images available "
            "(all on-disk files missing); cannot run Qwen-Edit."
        )

    # Truncate from the front: keep test images (tail) preferentially.
    if n_available > max_input_images:
        used = ordered[-max_input_images:]
        n_dropped = n_available - max_input_images
        truncation = "front_truncated"
    else:
        used = ordered
        n_dropped = 0
        truncation = "all_used"

    # Resize each image so the long side fits target_max_side.
    sized = [_resize_max_side(img, target_max_side) for img in used]

    # Compose final prompt. Same as Gemini: keep instruction + optional
    # task description; rely on the prompt text itself for layout cues.
    final_prompt = instruction
    if sample_text:
        final_prompt = f"{instruction}\n\nTask description:\n{sample_text}"

    generator = torch.Generator(device=device).manual_seed(int(seed))

    image = pipe(
        image=sized,
        prompt=final_prompt,
        negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    ).images[0]

    return image, {
        "seed": int(seed),
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "negative_prompt": negative_prompt,
        "n_examples_present": n_examples_kept,
        "n_test_images_present": len(test_images),
        "n_input_images_available": n_available,
        "n_input_images_used": len(sized),
        "n_input_images_dropped": n_dropped,
        "truncation": truncation,
        "max_input_images": max_input_images,
        "target_max_side": target_max_side,
        "resolution": f"{image.size[0]}x{image.size[1]}",
    }
