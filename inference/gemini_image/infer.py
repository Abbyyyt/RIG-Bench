"""
Gemini image-generation models (closed-source API) adapter.

Covers the two Gemini models evaluated in the paper:
    gemini-3-pro-image-preview       (Gemini 3 Pro Image, default)
    gemini-3.1-flash-image-preview   (Gemini 3.1 Flash Image)

The request is `inputs["contents"]` built by run_model.py, i.e. the content
order of the paper's Gemini runs: demonstration pairs (with text separators)
→ test input images → prompt template → "Task description:\\n<sample_text>".
Answer options are never sent. Images are sent as PNG bytes of the decoded
input files.

Retry policy (same as the paper runs): on HTTP 429 / RESOURCE_EXHAUSTED wait
for the server-suggested retryDelay (else 5 s, 10 s, 20 s, … capped at 60 s);
when a response contains no image, call again up to `max_retries_empty`
times. Any other API error fails the sample.

API key: $GEMINI_API_KEY (or $GOOGLE_API_KEY).

Adapter-level kwargs (set via --extra-kwargs):
    model_id          : str. default "gemini-3-pro-image-preview"
    max_retries_429   : int. default 5
    max_retries_empty : int. default 2
"""
from __future__ import annotations

import io
import os
import re
import time
from typing import Any, Optional

MODEL_INFO = {
    "name": "gemini-image",
    "version": "google/gemini-3-pro-image-preview",
    "kind": "closed-api-interleaved",
    "supports_context_images": True,
}


def load(device_map: str = "auto", **kwargs) -> Any:
    """No GPU needed. Create the google-genai client.

    `device_map` is accepted for orchestrator compat but ignored.
    """
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise EnvironmentError("Set GEMINI_API_KEY (or GOOGLE_API_KEY).")
    return {"client": genai.Client(api_key=api_key)}


def _parse_retry_delay(err_msg: str) -> Optional[float]:
    """Pull the suggested retry delay (seconds) out of a Gemini 429 error."""
    m = re.search(r"'retryDelay':\s*'(\d+(?:\.\d+)?)\s*s'", err_msg)
    if m:
        return float(m.group(1))
    m = re.search(r"retry in\s+(\d+(?:\.\d+)?)\s*s", err_msg)
    if m:
        return float(m.group(1))
    return None


def _is_rate_limit_error(err: BaseException) -> bool:
    s = repr(err)
    return ("429" in s) or ("RESOURCE_EXHAUSTED" in s)


def _extract_outputs(response) -> tuple[list[str], list[bytes]]:
    texts: list[str] = []
    images: list[bytes] = []
    parts = []
    candidates = getattr(response, "candidates", None) or []
    if candidates:
        content = getattr(candidates[0], "content", None)
        if content:
            parts = list(getattr(content, "parts", None) or [])
    if not parts:
        parts = list(getattr(response, "parts", None) or [])
    for p in parts:
        t = getattr(p, "text", None)
        if t:
            texts.append(t)
        inline = getattr(p, "inline_data", None)
        if inline is not None and getattr(inline, "data", None):
            images.append(inline.data)
    return texts, images


def generate(
    state,
    inputs: dict,
    sample_id: str = "",
    *,
    model_id: str = "gemini-3-pro-image-preview",
    max_retries_429: int = 5,
    max_retries_empty: int = 2,
    **_unused,
):
    from google.genai import types
    from PIL import Image

    client = state["client"]

    contents = []
    for item in inputs["contents"]:
        if isinstance(item, Image.Image):
            buf = io.BytesIO()
            item.save(buf, format="PNG")
            contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
        else:
            contents.append(item)

    retries_429 = 0
    retries_empty = 0
    while True:
        try:
            response = client.models.generate_content(
                model=model_id,
                contents=contents,
                config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
            )
        except Exception as exc:
            if not _is_rate_limit_error(exc) or retries_429 >= max_retries_429:
                raise
            retries_429 += 1
            wait = _parse_retry_delay(repr(exc)) or min(60.0, 5.0 * (2 ** (retries_429 - 1)))
            print(f"  [{sample_id}] 429 rate limit; sleeping {wait:.1f}s "
                  f"(retry {retries_429}/{max_retries_429})", flush=True)
            time.sleep(wait + 0.5)
            continue

        texts, images = _extract_outputs(response)
        if images or retries_empty >= max_retries_empty:
            break
        retries_empty += 1
        print(f"  [{sample_id}] empty image response; retrying "
              f"({retries_empty}/{max_retries_empty})", flush=True)
        time.sleep(1.0)

    if not images:
        raise RuntimeError(f"[{sample_id}] Gemini returned no image "
                           f"(text: {' '.join(texts)[:200]!r})")

    image = Image.open(io.BytesIO(images[0])).convert("RGB")
    n_imgs = sum(isinstance(x, Image.Image) for x in inputs["contents"])
    return image, {
        "model_id": model_id,
        "retries_429": retries_429,
        "retries_empty": retries_empty,
        "response_text": " ".join(texts)[:500] or None,
        "n_examples_present": sum(1 for ex in inputs["examples"]
                                  if ex["input_images"] or ex["output_images"]),
        "n_test_images_present": len(inputs["test_images"]),
        "n_input_images_used": n_imgs,
        "resolution": f"{image.size[0]}x{image.size[1]}",
    }
