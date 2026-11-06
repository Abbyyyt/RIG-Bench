"""
OpenAI gpt-image-1 (closed-source API) adapter.

Multi-image conditioned generation via OpenAI's images.edit endpoint.
gpt-image-1 supports up to 16 reference images natively — fits our
benchmark very well (no truncation needed for any sample).

API key: read from $OPENAI_API_KEY first, then ~/.cache/openai/api_key
(file mode 600). Never embed in source.

Pricing (2026-05): gpt-image-1 medium quality ~$0.04/image. 2000 samples
≈ $80. Lower with quality=low (~$0.01/image, ~$20 total).

Rate limits: tier-dependent. The adapter wraps API calls in a 429-retry
loop with exponential backoff. The orchestrator (`run_model.py`)
is sequential — fine if your tier is ≥4 (≥60 RPM); slower tiers may need
manual concurrency.

Adapter-level kwargs (set via --extra-kwargs):
    quality          : str. "low" | "medium" | "high" | "auto". default "medium"
    size             : str. "1024x1024" | "1024x1536" | "1536x1024" | "auto". default "1024x1024"
    max_input_images : int. cap on reference images sent. default 3
                       (matched to other image adapters for cross-model fairness)
    max_retries_429  : int. default 5
    timeout_seconds  : float. per-call OpenAI client timeout. default 600
    model_id         : str. "gpt-image-1" | "gpt-image-1-mini" | "gpt-image-1.5".
                       default "gpt-image-1"
"""
from __future__ import annotations

import base64
import io
import os
import time
from pathlib import Path
from typing import Any

MODEL_INFO = {
    "name": "gpt-image-1",
    "version": "openai/gpt-image-1",
    "kind": "closed-api-multi-image-edit",
    "supports_context_images": True,
}


def _resolve_api_key() -> str:
    """Resolution order: env > ~/.cache/openai/api_key file."""
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()
    key_file = Path.home() / ".cache" / "openai" / "api_key"
    if key_file.exists():
        return key_file.read_text(encoding="utf-8").strip()
    raise EnvironmentError(
        "OpenAI API key not found. Set OPENAI_API_KEY env var or "
        f"write the key to {key_file} (mode 600)."
    )


def load(device_map: str = "auto",
         model_id: str = "gpt-image-1",
         **kwargs) -> Any:
    """No GPU needed. Just create the OpenAI client.

    `device_map` is accepted for orchestrator compat but ignored.
    """
    import openai
    api_key = _resolve_api_key()
    client = openai.OpenAI(api_key=api_key)
    print(f"[gpt-image-1] client ready, model={model_id}")
    return {"client": client, "model": model_id}


def _pil_to_png_bytes(img):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return buf.getvalue()


def generate(
    state,
    inputs: dict,
    sample_id: str = "",
    *,
    quality: str = "medium",
    size: str = "1024x1024",
    max_input_images: int = 3,
    max_retries_429: int = 5,
    timeout_seconds: float = 600.0,
    model_id: str = None,    # if set, override state["model"]
    **_unused,
):
    import openai

    client = state["client"]
    model = model_id or state["model"]

    instruction  = inputs["prompt"]
    sample_text  = inputs.get("sample_text")
    test_images  = inputs["test_images"]
    examples     = inputs["examples"]

    # Same image-ordering policy as Qwen-Edit / BAGEL / Emu3.5 / FLUX.2:
    # examples (input then output) → test inputs at the tail.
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

    # Compose prompt (no image-position labels — gpt-image-1 attends over
    # all reference images and the prompt jointly).
    final_prompt = instruction
    if sample_text:
        final_prompt = f"{instruction}\n\nTask description:\n{sample_text}"

    # Convert PIL images to PNG bytes (the SDK accepts file-like objects;
    # we wrap each in a BytesIO with a `.name` attr so OpenAI's MIME-type
    # detection is happy).
    image_files = []
    for i, pil in enumerate(ordered):
        bio = io.BytesIO(_pil_to_png_bytes(pil))
        bio.name = f"ref_{i}.png"
        image_files.append(bio)

    # If sample has zero reference images, fall back to images.generate
    # (text-only). Should never happen on this dataset (all samples have
    # ≥1 input.images), but defensive.
    last_exc = None
    for attempt in range(max_retries_429 + 1):
        try:
            if image_files:
                response = client.images.edit(
                    model=model,
                    image=image_files if len(image_files) > 1 else image_files[0],
                    prompt=final_prompt,
                    size=size,
                    quality=quality,
                    timeout=timeout_seconds,
                )
            else:
                response = client.images.generate(
                    model=model,
                    prompt=final_prompt,
                    size=size,
                    quality=quality,
                    timeout=timeout_seconds,
                )
            break
        except openai.RateLimitError as e:
            last_exc = e
            if attempt >= max_retries_429:
                raise
            wait = 30 + attempt * 30  # 30, 60, 90, 120, 150 s
            print(f"  [{sample_id}] 429 rate limit, sleeping {wait}s "
                  f"(attempt {attempt+1}/{max_retries_429})", flush=True)
            # Re-seek the BytesIO objects (consumed on first call).
            for bio in image_files:
                bio.seek(0)
            time.sleep(wait)
        except openai.BadRequestError as e:
            # Most likely a content-policy / safety violation. Don't retry.
            raise RuntimeError(
                f"[{sample_id}] OpenAI BadRequestError: {e}"
            ) from e

    if response is None:
        raise RuntimeError(f"[{sample_id}] OpenAI call failed: {last_exc!r}")

    if not response.data:
        raise RuntimeError(f"[{sample_id}] OpenAI returned empty response.data")

    # Decode base64 → PIL.
    from PIL import Image
    b64 = response.data[0].b64_json
    if b64 is None:
        raise RuntimeError(
            f"[{sample_id}] OpenAI response had no b64_json (got url-only?)"
        )
    pil = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")

    return pil, {
        "model_id": model,
        "quality": quality,
        "size": size,
        "n_examples_present": n_examples_kept,
        "n_test_images_present": len(test_images),
        "n_input_images_available": n_total,
        "n_input_images_used": len(image_files),
        "n_input_images_dropped": n_dropped,
        "max_input_images": max_input_images,
        "resolution": f"{pil.size[0]}x{pil.size[1]}",
    }
