"""
Dummy generator. Returns a stamped 256x256 white image so the pipeline can
be smoke-tested without GPU / heavy deps.
"""
from __future__ import annotations

import time
from typing import Any

from PIL import Image, ImageDraw

MODEL_INFO = {"name": "dummy", "version": "0.1", "kind": "stub"}


def load(device_map: str = "auto", **kwargs) -> Any:
    return {"loaded_at": time.time()}


def generate(state, inputs: dict, sample_id: str = "", **kwargs):
    test_imgs = inputs.get("test_images") or []
    examples = inputs.get("examples") or []
    n_ex_imgs = sum(len(e.get("input_images") or []) + len(e.get("output_images") or [])
                    for e in examples)
    prompt = inputs.get("prompt") or ""

    img = Image.new("RGB", (256, 256), color="white")
    draw = ImageDraw.Draw(img)

    lines = [
        f"sid: {sample_id[:40]}",
        f"test_imgs: {len(test_imgs)}",
        f"examples: {len(examples)} ({n_ex_imgs} imgs)",
        "",
    ]
    # PIL's default bitmap font is latin-1 only (prompts contain e.g. em dashes)
    snippet = prompt.replace("\n", " ").encode("latin-1", "replace").decode("latin-1")
    for i in range(0, min(len(snippet), 270), 30):
        lines.append(snippet[i : i + 30])

    y = 8
    for line in lines:
        draw.text((10, y), line, fill="black")
        y += 16

    return img, {
        "seed": None,
        "kind": "stub",
        "n_test_images_present": len(test_imgs),
        "n_examples_present": len(examples),
    }
