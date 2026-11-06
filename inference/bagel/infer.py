"""
BAGEL (ByteDance-Seed/BAGEL-7B-MoT) adapter.

Multi-image conditioned generation via the official `InterleaveInferencer`
in third_party/BAGEL/inferencer.py. Natively supports interleaved input
sequences `[img, img, ..., img, text]` — exact fit for our benchmark.

Runtime layout (matches third_party/BAGEL/inference.ipynb):
  • Custom config tweaks on Qwen2Config + SiglipVisionConfig
  • VAE loaded separately via `modeling.autoencoder.load_ae`
  • `accelerate.load_checkpoint_and_dispatch` shards the model
  • bf16 inference under `torch.autocast`

The first call sets a global seed via random/np/torch (BAGEL has no
per-call seed kwarg). To use a per-sample seed, the adapter re-seeds
before each call.

Usage from the main script:

    python inference/run_model.py --model bagel \\
        --run-name bagel_v1 \\
        --extra-kwargs '{"num_timesteps":50,"cfg_text_scale":4.0,"cfg_img_scale":2.0,"seed":42}'

Adapter-level kwargs (set via --extra-kwargs):
    num_timesteps     : int.   default 50
    cfg_text_scale    : float. default 4.0
    cfg_img_scale     : float. default 2.0  (edit-style; 1.0 for pure T2I)
    cfg_interval      : list.  default [0.0, 1.0]      (text_channel renorm preset)
    cfg_renorm_min    : float. default 0.0
    cfg_renorm_type   : str.   default "text_channel"  (use "global" for pure T2I)
    timestep_shift    : float. default 3.0
    seed              : int.   default 42
    image_shapes      : tuple. default (1024, 1024)    (overridden internally
                                                        by last input image's
                                                        size; see notes)
    enable_taylorseer : bool.  default False
    max_input_images  : int.   default 0  (0 = unlimited)

Notes:
  • InterleaveInferencer overwrites `image_shapes` to the LAST input image's
    size on every loop iteration. If we end the input list with a string
    (the prompt), our `image_shapes` kwarg sticks. We always end with the
    prompt text → output resolution comes from `image_shapes`.
  • BAGEL's edit-style hyperparameters (cfg_img_scale=2.0, cfg_renorm_type=
    "text_channel", cfg_interval=[0.0, 1.0]) line up with notebook cell 20.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

# Make the cloned BAGEL repo importable. The adapter must be invoked from
# a working dir where third_party/BAGEL exists (the project root).
_BAGEL_DIR = Path(__file__).resolve().parents[2] / "third_party" / "BAGEL"
if str(_BAGEL_DIR) not in sys.path:
    sys.path.insert(0, str(_BAGEL_DIR))

MODEL_INFO = {
    "name": "bagel",
    "version": "ByteDance-Seed/BAGEL-7B-MoT",
    "kind": "unified-mllm-interleave",
    "supports_context_images": True,
}


def _resolve_local_model_path():
    """Return the local snapshot dir for BAGEL-7B-MoT.

    Honours BAGEL_MODEL_PATH if set; otherwise looks in the standard
    HuggingFace cache (HF_HOME / ~/.cache/huggingface) at the latest
    snapshot revision.
    """
    env = os.environ.get("BAGEL_MODEL_PATH")
    if env:
        p = Path(env)
        if not p.exists():
            raise FileNotFoundError(
                f"BAGEL_MODEL_PATH does not exist: {p}"
            )
        return str(p)

    hf_home = Path(os.environ.get("HF_HOME") or
                   (Path.home() / ".cache" / "huggingface"))
    snap_root = hf_home / "hub" / "models--ByteDance-Seed--BAGEL-7B-MoT" / "snapshots"
    if not snap_root.exists():
        raise FileNotFoundError(
            "BAGEL weights not found. First run:\n"
            "  hf download ByteDance-Seed/BAGEL-7B-MoT\n"
            f"or set BAGEL_MODEL_PATH=<path to snapshot dir>. Looked at: {snap_root}"
        )
    snaps = sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    if not snaps:
        raise FileNotFoundError(f"No snapshot under {snap_root}")
    return str(snaps[0])


def load(device_map: str = "auto", max_mem_per_gpu: str = "80GiB", **kwargs) -> Any:
    """Load BAGEL exactly as in third_party/BAGEL/inference.ipynb cells 4 + 6."""
    import torch
    from accelerate import infer_auto_device_map, init_empty_weights, load_checkpoint_and_dispatch

    # These imports require third_party/BAGEL on sys.path (handled above).
    from data.transforms import ImageTransform
    from data.data_utils import add_special_tokens
    from modeling.bagel import (
        BagelConfig, Bagel, Qwen2Config, Qwen2ForCausalLM,
        SiglipVisionConfig, SiglipVisionModel,
    )
    from modeling.qwen2 import Qwen2Tokenizer
    from modeling.autoencoder import load_ae

    model_path = _resolve_local_model_path()
    print(f"[bagel] model_path: {model_path}")

    # ── Configs — verbatim tweaks from inference.ipynb cell 4 ─────────────
    llm_config = Qwen2Config.from_json_file(os.path.join(model_path, "llm_config.json"))
    llm_config.qk_norm = True
    llm_config.tie_word_embeddings = False
    llm_config.layer_module = "Qwen2MoTDecoderLayer"

    vit_config = SiglipVisionConfig.from_json_file(os.path.join(model_path, "vit_config.json"))
    vit_config.rope = False
    vit_config.num_hidden_layers = vit_config.num_hidden_layers - 1

    vae_model, vae_config = load_ae(local_path=os.path.join(model_path, "ae.safetensors"))

    config = BagelConfig(
        visual_gen=True,
        visual_und=True,
        llm_config=llm_config,
        vit_config=vit_config,
        vae_config=vae_config,
        vit_max_num_patch_per_side=70,
        connector_act="gelu_pytorch_tanh",
        latent_patch_size=2,
        max_latent_size=64,
    )

    with init_empty_weights():
        language_model = Qwen2ForCausalLM(llm_config)
        vit_model = SiglipVisionModel(vit_config)
        model = Bagel(language_model, vit_model, config)
        model.vit_model.vision_model.embeddings.convert_conv2d_to_linear(vit_config, meta=True)

    tokenizer = Qwen2Tokenizer.from_pretrained(model_path)
    tokenizer, new_token_ids, _ = add_special_tokens(tokenizer)

    vae_transform = ImageTransform(1024, 512, 16)
    vit_transform = ImageTransform(980, 224, 14)

    # ── Device dispatch — verbatim from cell 6 ────────────────────────────
    device_map_inferred = infer_auto_device_map(
        model,
        max_memory={i: max_mem_per_gpu for i in range(torch.cuda.device_count())},
        no_split_module_classes=["Bagel", "Qwen2MoTDecoderLayer"],
    )

    same_device_modules = [
        "language_model.model.embed_tokens",
        "time_embedder",
        "latent_pos_embed",
        "vae2llm",
        "llm2vae",
        "connector",
        "vit_pos_embed",
    ]

    if torch.cuda.device_count() == 1:
        first_device = device_map_inferred.get(same_device_modules[0], "cuda:0")
        for k in same_device_modules:
            device_map_inferred[k] = first_device
    else:
        first_device = device_map_inferred.get(same_device_modules[0])
        for k in same_device_modules:
            if k in device_map_inferred:
                device_map_inferred[k] = first_device

    model = load_checkpoint_and_dispatch(
        model,
        checkpoint=os.path.join(model_path, "ema.safetensors"),
        device_map=device_map_inferred,
        offload_buffers=True,
        dtype=torch.bfloat16,
        force_hooks=True,
        offload_folder="/tmp/offload",
    )
    model = model.eval()
    print("[bagel] model loaded")

    from inferencer import InterleaveInferencer
    inferencer = InterleaveInferencer(
        model=model,
        vae_model=vae_model,
        tokenizer=tokenizer,
        vae_transform=vae_transform,
        vit_transform=vit_transform,
        new_token_ids=new_token_ids,
    )

    return {
        "inferencer": inferencer,
        "model_path": model_path,
        "torch_dtype": "torch.bfloat16",
    }


def _seed_global(seed: int):
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def generate(
    state,
    inputs: dict,
    sample_id: str = "",
    *,
    num_timesteps: int = 50,
    cfg_text_scale: float = 4.0,
    cfg_img_scale: float = 2.0,
    cfg_interval=(0.0, 1.0),
    cfg_renorm_min: float = 0.0,
    cfg_renorm_type: str = "text_channel",
    timestep_shift: float = 3.0,
    seed: int = 42,
    image_shapes=(1024, 1024),
    enable_taylorseer: bool = False,
    max_input_images: int = 0,
    **_unused,
):
    inferencer = state["inferencer"]

    instruction  = inputs["prompt"]
    sample_text  = inputs.get("sample_text")
    test_images  = inputs["test_images"]
    examples     = inputs["examples"]

    # Build interleaved sequence: example pairs (input then output) → test
    # inputs → prompt text. Order matches evaluation_code/run_full_gemini.py
    # `build_contents`. The trailing string (prompt) is what the
    # InterleaveInferencer treats as the "current turn" to generate from,
    # AND it preserves our `image_shapes` kwarg (otherwise the loop
    # silently overwrites `image_shapes` to the last input image's size).
    interleaved: list = []
    n_examples_kept = 0
    for ex in examples:
        if ex["input_images"] or ex["output_images"]:
            n_examples_kept += 1
        interleaved.extend(ex["input_images"])
        interleaved.extend(ex["output_images"])
    interleaved.extend(test_images)

    n_total_imgs = len(interleaved)
    if max_input_images and n_total_imgs > max_input_images:
        # Keep the tail (test images first) — same policy as Qwen-Edit.
        interleaved = interleaved[-max_input_images:]
        n_dropped = n_total_imgs - len(interleaved)
    else:
        n_dropped = 0

    # Append the text prompt last.
    final_prompt = instruction
    if sample_text:
        final_prompt = f"{instruction}\n\nTask description:\n{sample_text}"
    interleaved.append(final_prompt)

    _seed_global(int(seed))

    output_list = inferencer.interleave_inference(
        input_lists=interleaved,
        cfg_text_scale=cfg_text_scale,
        cfg_img_scale=cfg_img_scale,
        cfg_interval=list(cfg_interval),
        cfg_renorm_min=cfg_renorm_min,
        cfg_renorm_type=cfg_renorm_type,
        timestep_shift=timestep_shift,
        num_timesteps=num_timesteps,
        image_shapes=tuple(image_shapes),
        enable_taylorseer=enable_taylorseer,
    )

    from PIL import Image as PILImage
    image = next((x for x in output_list if isinstance(x, PILImage.Image)), None)
    if image is None:
        raise RuntimeError(f"[{sample_id}] BAGEL returned no PIL image")

    return image, {
        "seed": int(seed),
        "num_timesteps": num_timesteps,
        "cfg_text_scale": cfg_text_scale,
        "cfg_img_scale": cfg_img_scale,
        "cfg_interval": list(cfg_interval),
        "cfg_renorm_type": cfg_renorm_type,
        "timestep_shift": timestep_shift,
        "n_examples_present": n_examples_kept,
        "n_test_images_present": len(test_images),
        "n_input_images_available": n_total_imgs,
        "n_input_images_used": len(interleaved) - 1,  # minus the trailing text
        "n_input_images_dropped": n_dropped,
        "max_input_images": max_input_images,
        "resolution": f"{image.size[0]}x{image.size[1]}",
    }
