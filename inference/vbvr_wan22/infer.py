"""
VBVR-Wan2.2 (Video-Reason/VBVR-Wan2.2) adapter.

VBVR-Wan2.2 is a fine-tune of Wan2.2-I2V-A14B trained on the VBVR (Very
Big Video Reasoning) dataset. The architecture is identical, so we just
delegate to the Wan2.2-I2V adapter with a different model_repo.

Per the model card: "VBVR-Wan2.2 is trained from Wan2.2-I2V-A14B without
architectural modifications". Same single-image conditioning, same
14B param count, the same two-GPU setup used for Wan2.2 in the paper.

Adapter-level kwargs are identical to wan22_i2v's — see
[inference/wan22_i2v/infer.py](../wan22_i2v/infer.py).
"""
from __future__ import annotations

from typing import Any

from wan22_i2v.infer import generate as _wan22_generate

MODEL_INFO = {
    "name": "vbvr-wan2.2",
    "version": "Video-Reason/VBVR-Wan2.2",
    "kind": "video-i2v-last-frame",
    "supports_context_images": True,  # 1 image only
}


def load(device_map: str = "cuda", **kwargs) -> Any:
    """Same loader as wan22_i2v but pointing at the VBVR fine-tune."""
    # Delegate to the Wan2.2-I2V loader with VBVR's model_repo.
    from wan22_i2v.infer import load as _wan22_load
    return _wan22_load(
        device_map=device_map,
        model_repo="Video-Reason/VBVR-Wan2.2",
        **kwargs,
    )


def generate(state, inputs: dict, sample_id: str = "", **kwargs):
    return _wan22_generate(state, inputs, sample_id=sample_id, **kwargs)
