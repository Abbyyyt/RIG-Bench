"""
Wan2.2-I2V-A14B (Wan-AI/Wan2.2-I2V-A14B-Diffusers) adapter.

Image-to-video generation via the diffusers `WanImageToVideoPipeline`.
We use the diffusers-format checkpoint (`Wan-AI/Wan2.2-I2V-A14B-Diffusers`)
NOT the native Wan2.2 layout, because:
  • diffusers API is cleaner (single from_pretrained, model.frames output)
  • VBVR-Wan2.2 ships in diffusers format, so both adapters share code path
  • no need to import the third_party/Wan2.2/wan custom package

Adapter behavior:
  • Examples are DROPPED entirely (Wan2.2 only supports 1 image input).
  • Concept-based samples (Bongard-HOI / Bongard-RWR+) are excluded at the
    orchestrator level (run_model.py --exclude-main-family Concept-based).
  • This adapter takes ONLY sample.input.images[0] as the start frame.
  • Output: last frame as PIL.Image (output_type="video_last_frame")
  • Side artifact: full mp4 saved to <run_dir>/videos/<sample_id>.mp4

Hardware: single H100 80GB. Pipeline uses `enable_model_cpu_offload()`
to keep VRAM under control during 14B inference.

Adapter-level kwargs (set via --extra-kwargs):
    num_frames        : int.   default 81   (4n+1 typical Wan convention)
    num_inference_steps : int. default 40
    guidance_scale    : float. default 5.0
    seed              : int.   default 42
    height            : int.   default None (preserve input image)
    width             : int.   default None (preserve input image)
    save_video        : bool.  default True (writes mp4 side artifact)
    fps               : int.   default 16
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

MODEL_INFO = {
    "name": "wan2.2-i2v",
    "version": "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    "kind": "video-i2v-last-frame",
    "supports_context_images": True,  # 1 image only
}

# Default Wan2.2 negative prompt (from third_party/Wan2.2/wan/configs/shared_config.py).
# This drastically improves output quality per the model card.
DEFAULT_NEG_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def _resolve_local_path(model_repo: str) -> str:
    """Find local HF snapshot dir."""
    env_override = os.environ.get("WAN22_MODEL_PATH")
    if env_override:
        return env_override
    hf_home = Path(os.environ.get("HF_HOME") or
                   (Path.home() / ".cache" / "huggingface"))
    cache_name = "models--" + model_repo.replace("/", "--")
    snap_root = hf_home / "hub" / cache_name / "snapshots"
    if not snap_root.exists():
        raise FileNotFoundError(
            f"Weights not found. First run:\n"
            f"  hf download {model_repo}\n"
            f"or set WAN22_MODEL_PATH. Looked at: {snap_root}"
        )
    snaps = sorted(snap_root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
    if not snaps:
        raise FileNotFoundError(f"No snapshot under {snap_root}")
    return str(snaps[0])


def load(
    device_map: str = "balanced",
    model_repo: str = "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    **kwargs,
) -> Any:
    """Load WanImageToVideoPipeline from a diffusers-format checkpoint.

    `device_map="balanced"` (default) shards across 2× H100. The 14B+14B dual
    transformer (high_noise + low_noise) does NOT fit on single H100 80GB
    even with `enable_model_cpu_offload` + VAE tiling — verified by OOM at
    720p+81fr, 480p+49fr and 480p+9fr.
    The OOM happens at denoising step 0 because diffusers transitions
    between high_noise and low_noise transformers WITHIN the denoising
    loop (controlled by `boundary_ratio`), so both must be reachable.

    Set `device_map="cuda"` only if you genuinely have 2× H100 budget
    elsewhere allocated and want to fall back to model_cpu_offload.
    """
    import torch
    from diffusers import WanImageToVideoPipeline, AutoencoderKLWan

    # The orchestrator default is "auto" which diffusers' Wan pipeline
    # doesn't accept — translate to "balanced".
    if device_map == "auto":
        device_map = "balanced"

    model_path = _resolve_local_path(model_repo)
    print(f"[wan22-i2v] model_path: {model_path}  device_map: {device_map}")

    # VAE in fp32 per VBVR's example (numerical stability).
    vae = AutoencoderKLWan.from_pretrained(
        model_path, subfolder="vae", torch_dtype=torch.float32,
    )

    if device_map == "balanced":
        # Multi-GPU sharding via accelerate. No cpu_offload needed.
        # Caveat: the externally-loaded VAE is on CPU by default and
        # `device_map="balanced"` does NOT cover externally-passed modules,
        # so VAE encode hits "input on cuda, weight on cpu" RuntimeError.
        # Pin VAE to cuda:0 explicitly.
        vae = vae.to("cuda:0")
        pipe = WanImageToVideoPipeline.from_pretrained(
            model_path,
            vae=vae,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
    else:
        # Single-GPU fallback — cpu_offload + VAE tiling. Empirically OOMs
        # at step 0 on a single 80GB H100, see comment above.
        pipe = WanImageToVideoPipeline.from_pretrained(
            model_path,
            vae=vae,
            torch_dtype=torch.bfloat16,
        )
        pipe.enable_model_cpu_offload()

    # VAE tiling — chunks VAE encode/decode along H/W. Mandatory for the
    # 81-frame × 720p combination on single H100; without it the
    # latents tensor at the boundary between transformer & VAE OOMs.
    try:
        pipe.vae.enable_tiling()
        print("[wan22-i2v] VAE tiling enabled")
    except Exception as e:
        print(f"[wan22-i2v] VAE tiling not available: {e}")

    print("[wan22-i2v] pipeline loaded")
    return {
        "pipe": pipe,
        "model_path": model_path,
        "model_repo": model_repo,
    }


def generate(
    state,
    inputs: dict,
    sample_id: str = "",
    *,
    num_frames: int = 81,
    num_inference_steps: int = 40,
    guidance_scale: float = 5.0,
    seed: int = 42,
    height: Optional[int] = None,
    width: Optional[int] = None,
    negative_prompt: Optional[str] = None,
    save_video: bool = True,
    fps: int = 16,
    **_unused,
):
    import torch
    from PIL import Image
    from diffusers.utils import export_to_video

    pipe = state["pipe"]
    instruction  = inputs["prompt"]
    sample_text  = inputs.get("sample_text")
    test_images  = inputs["test_images"]

    if not test_images:
        raise RuntimeError(
            f"[{sample_id}] no test images available; can't run Wan2.2-I2V."
        )

    # Single-image conditioning: take the first test image as the start frame.
    start_frame = test_images[0].convert("RGB")

    final_prompt = instruction
    if sample_text:
        final_prompt = f"{instruction}\n\n{sample_text}"

    if negative_prompt is None:
        negative_prompt = DEFAULT_NEG_PROMPT

    # Inherit input image's resolution unless caller overrode it.
    if height is None or width is None:
        width, height = start_frame.size

    generator = torch.Generator(device="cpu").manual_seed(int(seed))

    output = pipe(
        image=start_frame,
        prompt=final_prompt,
        negative_prompt=negative_prompt,
        height=height,
        width=width,
        num_frames=num_frames,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        generator=generator,
    )

    # output.frames[0] is typically a list[PIL.Image], but some diffusers
    # versions return a numpy array of shape (T, H, W, 3) — handle both.
    frames = output.frames[0]
    if frames is None or len(frames) == 0:
        raise RuntimeError(f"[{sample_id}] pipeline returned no frames")
    n_frames_out = len(frames)
    last_frame = frames[-1]
    if not isinstance(last_frame, Image.Image):
        # numpy uint8 array (H, W, 3) → PIL
        import numpy as np
        arr = last_frame
        if hasattr(arr, "dtype") and arr.dtype != np.uint8:
            arr = (arr.clip(0, 1) * 255).astype(np.uint8) if arr.max() <= 1.0 \
                  else arr.astype(np.uint8)
        last_frame = Image.fromarray(arr)

    extra_meta = {
        "seed": int(seed),
        "num_frames": num_frames,
        "n_frames_generated": n_frames_out,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "fps": fps,
        "negative_prompt_used": (negative_prompt[:80] + "…")
                                if negative_prompt else None,
        "n_test_images_present": len(test_images),
        "n_examples_dropped": len(inputs.get("examples") or []),
        "output_type": "video_last_frame",
        "resolution": f"{last_frame.size[0]}x{last_frame.size[1]}",
    }

    # Save full mp4 as side artifact.
    if save_video:
        run_dir = state.get("run_dir")
        if run_dir is None:
            extra_meta["video_side_artifact"] = None
        else:
            video_dir = Path(run_dir) / "videos"
            video_dir.mkdir(exist_ok=True)
            mp4_path = video_dir / f"{sample_id}.mp4"
            try:
                export_to_video(frames, str(mp4_path), fps=fps)
                extra_meta["video_side_artifact"] = f"videos/{sample_id}.mp4"
            except Exception as e:
                extra_meta["video_side_artifact"] = None
                extra_meta["video_save_error"] = repr(e)

    return last_frame, extra_meta
