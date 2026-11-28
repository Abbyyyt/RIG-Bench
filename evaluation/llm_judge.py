"""
llm_judge.py — LLM-as-judge evaluation for RIG-Bench.

For each sample in predictions.jsonl that has a generated image, calls a
vision-capable LLM judge N times and averages the three dimension scores
(visual_quality, structural_alignment, reasoning_correctness) into a weighted
composite.  Results are written to <run_dir>/judge_scores.jsonl.

Usage
-----
    python score_llm_judge.py \\
        --predictions full_runs/full_<run>/predictions.jsonl \\
        --output      full_runs/full_<run>/judge_scores.jsonl \\
        [--rubrics    rubrics.yaml]                  # default: same dir as script
        [--n-runs     3]                             # judge calls per sample (default: 3)
        [--judge-model gemini-3.1-flash]             # default; or gemini-2.5-pro / gpt-4o
        [--workers    4]                             # concurrent samples
        [--skip-existing]                            # resume from partial output
        [--subtasks   matrix_reasoning rule_transfer]  # filter; default: all
        [--limit      100]                           # process at most N samples

Output schema (one JSON object per line)
-----------------------------------------
{
  "sample_id": str,
  "subtask": str,
  "family": str,
  "generated_image_path": str,
  "ground_truth_image_path": str,
  "scores": [
    {
      "run": int,
      "visual_quality": int,        // 0–5
      "structural_alignment": int,  // 0–5
      "reasoning_correctness": int, // 0–5
      "composite": float,           // weighted 0–5
      "reasoning_text": str
    }, ...
  ],
  "mean_visual_quality": float,
  "mean_structural_alignment": float,
  "mean_reasoning_correctness": float,
  "mean_composite": float,
  "std_composite": float,
  "n_runs_ok": int
}
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

# ── Google GenAI SDK ──────────────────────────────────────────────────────
try:
    from google import genai
    from google.genai import types as gtypes
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

# ── Optional OpenAI fallback ──────────────────────────────────────────────
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_RUBRICS = SCRIPT_DIR / "rubrics.yaml"
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "RIG-Bench"
DEFAULT_SAMPLES_FILE = DEFAULT_DATA_ROOT / "samples.jsonl"
DEFAULT_API_KEY = ""  # leave empty; pass --api-key or set GEMINI_API_KEY / GOOGLE_API_KEY
WEIGHTS = {"visual_quality": 0.15, "structural_alignment": 0.20, "reasoning_correctness": 0.65}
DIMENSIONS = list(WEIGHTS.keys())

SYSTEM_PROMPT = """\
You are an expert evaluator for a visual reasoning benchmark.
You will be shown:
  1. A TASK DESCRIPTION explaining what the AI model was asked to do.
  2. INPUT CONTEXT IMAGES that were provided to the model.
  3. A GENERATED IMAGE produced by the model.
  4. A GROUND TRUTH IMAGE (the correct answer).
  5. A SCORING RUBRIC with three dimensions, each scored 0–5.

Your job is to score the GENERATED IMAGE on each dimension according to the rubric.

Instructions
------------
- Think step by step. First examine the generated image relative to the input
  context and ground truth, then score each dimension.
- Be strict but fair. Use the full range 0–5; do not cluster scores.
- Output ONLY a JSON block at the very end of your response in this exact format:
  {
    "reasoning": "<your chain-of-thought, ≤300 words>",
    "visual_quality": <int 0-5>,
    "structural_alignment": <int 0-5>,
    "reasoning_correctness": <int 0-5>
  }
- Do not output anything after the JSON block.
"""

# ─────────────────────────────────────────────────────────────────────────────
# Rubric loading
# ─────────────────────────────────────────────────────────────────────────────

def load_rubrics(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_rubric_text(rubrics: dict, subtask: str) -> str:
    """Return the rubric section of the judge prompt for a given subtask."""
    dims = rubrics["dimensions"]
    sub = rubrics["subtasks"].get(subtask)
    if sub is None:
        raise KeyError(f"No rubric found for subtask '{subtask}'")

    lines = []

    # Task description
    lines.append("=== TASK DESCRIPTION ===")
    lines.append(sub["task_description"].strip())
    lines.append("")

    if sub.get("judge_notes"):
        lines.append("=== EVALUATOR NOTES ===")
        lines.append(sub["judge_notes"].strip())
        lines.append("")

    lines.append("=== SCORING RUBRIC ===")
    lines.append("Score each dimension 0–5 using the anchors below.\n")

    # ── Dimension 1: Visual Quality ──────────────────────────────────────
    lines.append(f"[1] Visual Quality (weight 0.15)")
    lines.append(dims["visual_quality"]["description"].strip())
    for score, anchor in dims["visual_quality"]["anchors"].items():
        lines.append(f"  {score}: {anchor.strip()}")
    lines.append("")

    # ── Dimension 2: Structural Alignment ────────────────────────────────
    lines.append(f"[2] Structural Alignment (weight 0.20)")
    lines.append(dims["structural_alignment"]["description"].strip())
    for score, anchor in dims["structural_alignment"]["anchors"].items():
        lines.append(f"  {score}: {anchor.strip()}")
    lines.append("")

    # ── Dimension 3: Reasoning Correctness (per-subtask) ─────────────────
    lines.append(f"[3] Reasoning Correctness (weight 0.65)")
    lines.append(sub["rc_description"].strip())
    for score, anchor in sub["rc_anchors"].items():
        lines.append(f"  {score}: {anchor.strip()}")
    lines.append("")

    lines.append("Composite score = 0.15×VQ + 0.20×SA + 0.65×RC  (range 0–5).")

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Image loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def read_image_bytes(path: str) -> bytes | None:
    try:
        with open(path, "rb") as f:
            return f.read()
    except Exception:
        return None


def mime_from_path(path: str) -> str:
    ext = Path(path).suffix.lower()
    return {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
            "gif": "image/gif", "webp": "image/webp"}.get(ext.lstrip("."), "image/png")


def resolve_path(path: str | None, data_root: Path) -> str | None:
    if not path:
        return path
    p = Path(path)
    if p.is_absolute():
        return str(p)
    return str(data_root / p)


def resolve_sample_paths(
    sample: dict,
    data_root: Path,
    run_dir: Path | None = None,
    samples_index: dict[str, dict] | None = None,
) -> dict:
    """Resolve image paths for one prediction record.

    Handles two schemas:
      * legacy seed_predictions/*.jsonl  — `generated_image_path`, `input_image_paths`, ...
      * runner outputs/<run>/metadata.jsonl — `image_path` (rel to run_dir),
        `target_image_ref` (rel to data_root), no input list (looked up in
        samples_index by sample_id).
    """

    # ── generated image: prefer explicit *_path, fall back to runner's image_path
    if not sample.get("generated_image_path") and not sample.get("output_image_path"):
        if sample.get("image_path") and run_dir is not None:
            sample["generated_image_path"] = resolve_path(sample["image_path"], run_dir)

    for key in ["generated_image_path", "output_image_path"]:
        if sample.get(key):
            sample[key] = resolve_path(sample[key], data_root)

    # ── ground truth: prefer *_path, fall back to runner's target_image_ref
    if not sample.get("ground_truth_image_path") and not sample.get("target_image_path"):
        if sample.get("target_image_ref"):
            sample["ground_truth_image_path"] = sample["target_image_ref"]

    for key in ["ground_truth_image_path", "target_image_path"]:
        if sample.get(key):
            sample[key] = resolve_path(sample[key], data_root)

    # ── input context images: explicit list wins; else look up in dataset
    explicit_inputs = sample.get("input_image_paths") or []
    if not explicit_inputs and samples_index is not None:
        ds_entry = samples_index.get(str(sample.get("sample_id", "")))
        if ds_entry:
            for img in (ds_entry.get("input", {}).get("images") or []):
                p = img.get("path") if isinstance(img, dict) else img
                if p:
                    explicit_inputs.append(p)
            # inference/run_model.py always writes both fields (sample_text is
            # null when the sample has no task description); only fill them
            # for predictions produced by other tools.
            if "prompt" not in sample:
                sample["prompt"] = ds_entry.get("input", {}).get("text", "") or ""
            if "sample_text" not in sample:
                sample["sample_text"] = ds_entry.get("input", {}).get("text", "") or ""
            if not sample.get("subtask"):
                sample["subtask"] = ds_entry.get("subtask", "")
            if not sample.get("main_family") and not sample.get("family"):
                sample["main_family"] = ds_entry.get("main_family", "")

    sample["input_image_paths"] = [
        resolve_path(path, data_root) for path in explicit_inputs if path
    ]

    resolved_examples = []
    for item in sample.get("example_image_paths") or []:
        if isinstance(item, dict):
            item = dict(item)
            if item.get("path"):
                item["path"] = resolve_path(item["path"], data_root)
            resolved_examples.append(item)
        elif item:
            resolved_examples.append(resolve_path(str(item), data_root))
    sample["example_image_paths"] = resolved_examples

    if isinstance(sample.get("option_image_paths"), dict):
        sample["option_image_paths"] = {
            str(key): resolve_path(value, data_root)
            for key, value in sample["option_image_paths"].items()
            if value
        }
    return sample


# ─────────────────────────────────────────────────────────────────────────────
# Judge call — Gemini
# ─────────────────────────────────────────────────────────────────────────────

_gemini_client: genai.Client | None = None
_gemini_lock = threading.Lock()
_explicit_gemini_api_key: str | None = None


def get_gemini_client() -> genai.Client:
    global _gemini_client
    with _gemini_lock:
        if _gemini_client is None:
            api_key = (
                _explicit_gemini_api_key
                or DEFAULT_API_KEY
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
            )
            if not api_key:
                raise EnvironmentError(
                    "Set DEFAULT_API_KEY in this file, pass --api-key, "
                    "or set GEMINI_API_KEY / GOOGLE_API_KEY"
                )
            _gemini_client = genai.Client(api_key=api_key)
        return _gemini_client


def call_gemini_judge(
    model: str,
    rubric_text: str,
    task_prompt: str,
    sample_text: str,
    context_image_paths: list[str],
    generated_image_path: str,
    ground_truth_image_path: str,
    temperature: float,
) -> str:
    client = get_gemini_client()

    parts: list[Any] = [SYSTEM_PROMPT, "\n\n"]
    if task_prompt or sample_text:
        parts.append("=== INSTANCE PROMPT GIVEN TO THE MODEL ===\n")
        if task_prompt:
            parts.append(task_prompt.strip() + "\n")
        if sample_text:
            parts.append("Task description:\n" + sample_text.strip() + "\n")
        parts.append("\n")

    # Context images
    if context_image_paths:
        parts.append("=== INPUT CONTEXT IMAGES ===\n")
        for p in context_image_paths[:8]:  # cap to avoid token overflow
            data = read_image_bytes(p)
            if data:
                parts.append(gtypes.Part.from_bytes(data=data, mime_type=mime_from_path(p)))
        parts.append("\n")

    # Generated image
    parts.append("\n=== GENERATED IMAGE ===\n")
    gen_data = read_image_bytes(generated_image_path)
    if gen_data:
        parts.append(gtypes.Part.from_bytes(data=gen_data, mime_type=mime_from_path(generated_image_path)))
    else:
        parts.append("[Generated image not found — score Visual Quality 0]\n")

    # Ground truth
    parts.append("\n=== GROUND TRUTH IMAGE ===\n")
    gt_data = read_image_bytes(ground_truth_image_path)
    if gt_data:
        parts.append(gtypes.Part.from_bytes(data=gt_data, mime_type=mime_from_path(ground_truth_image_path)))
    else:
        parts.append("[Ground truth image not available]\n")

    parts.append("\n" + rubric_text)
    parts.append("\n\nNow score the generated image. Output your JSON at the end.")

    cfg_kwargs: dict[str, Any] = {
        "temperature": temperature,
        "max_output_tokens": 4096,
    }
    # Gemini 3 defaults to thinking, which eats the output budget. Disable it.
    try:
        cfg_kwargs["thinking_config"] = gtypes.ThinkingConfig(thinking_budget=0)
    except Exception:
        pass

    response = client.models.generate_content(
        model=model,
        contents=parts,
        config=gtypes.GenerateContentConfig(**cfg_kwargs),
    )
    return response.text or ""


# ─────────────────────────────────────────────────────────────────────────────
# Judge call — OpenAI (GPT-4o)
# ─────────────────────────────────────────────────────────────────────────────

def _image_url(path: str) -> dict:
    data = read_image_bytes(path)
    if data is None:
        return {"type": "text", "text": f"[Image not found: {path}]"}
    b64 = base64.b64encode(data).decode()
    mime = mime_from_path(path)
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}", "detail": "high"}}


def call_openai_judge(
    model: str,
    rubric_text: str,
    task_prompt: str,
    sample_text: str,
    context_image_paths: list[str],
    generated_image_path: str,
    ground_truth_image_path: str,
    temperature: float,
) -> str:
    client = openai.OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    content: list[dict] = [{"type": "text", "text": SYSTEM_PROMPT + "\n\n"}]
    if task_prompt or sample_text:
        text = "=== INSTANCE PROMPT GIVEN TO THE MODEL ===\n"
        if task_prompt:
            text += task_prompt.strip() + "\n"
        if sample_text:
            text += "Task description:\n" + sample_text.strip() + "\n"
        content.append({"type": "text", "text": text})

    if context_image_paths:
        content.append({"type": "text", "text": "=== INPUT CONTEXT IMAGES ==="})
        for p in context_image_paths[:8]:
            content.append(_image_url(p))

    content.append({"type": "text", "text": "\n=== GENERATED IMAGE ==="})
    content.append(_image_url(generated_image_path))

    content.append({"type": "text", "text": "\n=== GROUND TRUTH IMAGE ==="})
    content.append(_image_url(ground_truth_image_path))

    content.append({"type": "text", "text": "\n" + rubric_text})
    content.append({"type": "text", "text": "\n\nNow score the generated image. Output your JSON at the end."})

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        temperature=temperature,
        max_tokens=512,
    )
    return resp.choices[0].message.content or ""


# ─────────────────────────────────────────────────────────────────────────────
# Response parsing
# ─────────────────────────────────────────────────────────────────────────────

def _extract_json_objects(text: str) -> list[str]:
    """Brace-balanced scan: returns every top-level {...} substring in order."""
    out: list[str] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start >= 0:
                    out.append(text[start : i + 1])
                    start = -1
    return out


def parse_scores(text: str) -> dict | None:
    """Extract and validate the JSON score block from judge output."""
    candidates = _extract_json_objects(text)
    # Prefer the last block that mentions visual_quality (the score block).
    obj = None
    for blk in reversed(candidates):
        if "visual_quality" not in blk:
            continue
        try:
            obj = json.loads(blk)
            break
        except json.JSONDecodeError:
            continue
    if obj is None:
        return None

    out = {}
    for dim in DIMENSIONS:
        val = obj.get(dim)
        if val is None:
            return None
        try:
            v = int(round(float(val)))
        except (TypeError, ValueError):
            return None
        if not (0 <= v <= 5):
            return None
        out[dim] = v

    out["reasoning_text"] = str(obj.get("reasoning", ""))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Composite score
# ─────────────────────────────────────────────────────────────────────────────

def composite(scores: dict) -> float:
    return sum(WEIGHTS[d] * scores[d] for d in DIMENSIONS)


# ─────────────────────────────────────────────────────────────────────────────
# Per-sample scoring
# ─────────────────────────────────────────────────────────────────────────────

def score_sample(
    sample: dict,
    rubrics: dict,
    n_runs: int,
    judge_model: str,
    judge_provider: str,
    temperature: float,
    verbose: bool,
) -> dict:
    subtask = sample.get("subtask", "")
    try:
        rubric_text = build_rubric_text(rubrics, subtask)
    except KeyError as e:
        return {"error": str(e)}

    gen_path = sample.get("generated_image_path") or sample.get("output_image_path", "")
    gt_path = sample.get("ground_truth_image_path") or sample.get("target_image_path", "")
    ctx_paths = list(sample.get("input_image_paths") or [])
    for item in sample.get("example_image_paths") or []:
        if isinstance(item, dict):
            path = item.get("path")
            if path:
                ctx_paths.append(path)
        elif item:
            ctx_paths.append(str(item))
    task_prompt = sample.get("prompt") or ""
    sample_text = sample.get("sample_text") or ""

    run_results = []
    retries_parse = 0

    for run_i in range(n_runs):
        for attempt in range(3):
            try:
                if judge_provider == "gemini":
                    raw = call_gemini_judge(
                        judge_model, rubric_text, task_prompt, sample_text, ctx_paths,
                        gen_path, gt_path, temperature,
                    )
                else:
                    raw = call_openai_judge(
                        judge_model, rubric_text, task_prompt, sample_text, ctx_paths,
                        gen_path, gt_path, temperature,
                    )
            except Exception as exc:
                errmsg = str(exc)
                if "429" in errmsg or "RESOURCE_EXHAUSTED" in errmsg:
                    wait = 30 + attempt * 30
                    if verbose:
                        print(f"  [judge] 429 on run {run_i}, sleeping {wait}s", flush=True)
                    time.sleep(wait)
                    continue
                if verbose:
                    print(f"  [judge] API error run {run_i}: {exc}", flush=True)
                break

            parsed = parse_scores(raw)
            if parsed is None:
                retries_parse += 1
                if verbose:
                    print(f"  [judge] parse failed run {run_i} attempt {attempt}", flush=True)
                    print(repr(raw)[:500])
                time.sleep(1)
                continue

            run_results.append({
                "run": run_i,
                **{d: parsed[d] for d in DIMENSIONS},
                "composite": composite(parsed),
                "reasoning_text": parsed["reasoning_text"],
            })
            break  # successful run

    if not run_results:
        return {"error": "all judge runs failed", "n_runs_ok": 0}

    def mean_dim(d):
        return statistics.mean(r[d] for r in run_results)

    composites = [r["composite"] for r in run_results]

    return {
        "scores": run_results,
        "mean_visual_quality": mean_dim("visual_quality"),
        "mean_structural_alignment": mean_dim("structural_alignment"),
        "mean_reasoning_correctness": mean_dim("reasoning_correctness"),
        "mean_composite": statistics.mean(composites),
        "std_composite": statistics.stdev(composites) if len(composites) > 1 else 0.0,
        "n_runs_ok": len(run_results),
        "retries_parse": retries_parse,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="LLM-as-judge scorer for RIG-Bench")
    p.add_argument("--predictions", required=True, help="Path to predictions.jsonl")
    p.add_argument("--output", required=True, help="Output judge_scores.jsonl path")
    p.add_argument("--api-key", default=None,
                   help="Gemini API key. If omitted, uses GEMINI_API_KEY or GOOGLE_API_KEY.")
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT),
                   help="Dataset root (resolves target_image_ref / dataset-relative paths). "
                        f"Default: {DEFAULT_DATA_ROOT}")
    p.add_argument("--samples-file", default=str(DEFAULT_SAMPLES_FILE),
                   help="samples.jsonl used to look up input/context image paths when "
                        f"the predictions file omits them. Default: {DEFAULT_SAMPLES_FILE}")
    p.add_argument("--rubrics", default=str(DEFAULT_RUBRICS), help="rubrics.yaml path")
    p.add_argument("--n-runs", type=int, default=3)
    p.add_argument("--judge-model", default="gemini-3.1-flash",
                   help="Judge model id (default: gemini-3.1-flash). "
                        "Examples: gemini-3.1-flash, gemini-2.5-pro, gpt-4o.")
    p.add_argument("--judge-provider", default="gemini", choices=["gemini", "openai"])
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--subtasks", nargs="*", help="Only score these subtasks")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    global _explicit_gemini_api_key
    _explicit_gemini_api_key = args.api_key

    # Validate dependencies
    if args.judge_provider == "gemini" and not GENAI_AVAILABLE:
        sys.exit("google-genai not installed. Run: pip install google-genai")
    if args.judge_provider == "openai" and not OPENAI_AVAILABLE:
        sys.exit("openai not installed. Run: pip install openai")

    rubrics = load_rubrics(Path(args.rubrics))
    if args.verbose:
        print(f"Loaded rubrics for subtasks: {list(rubrics['subtasks'].keys())}", flush=True)

    # ── Load predictions ──────────────────────────────────────────────────
    preds_path = Path(args.predictions).resolve()
    data_root = Path(args.data_root).resolve()
    run_dir = preds_path.parent  # for resolving runner-style relative image_path

    # Index dataset samples by sample_id so we can recover input/context image
    # paths for predictions files that omit them (e.g. runner metadata.jsonl).
    samples_index: dict[str, dict] = {}
    samples_file = Path(args.samples_file)
    if samples_file.exists():
        with open(samples_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                sid = str(obj.get("sample_id", ""))
                if sid:
                    samples_index[sid] = obj
        if args.verbose:
            print(f"Indexed {len(samples_index)} dataset samples from {samples_file}", flush=True)
    else:
        if args.verbose:
            print(f"[warn] samples-file not found: {samples_file}", flush=True)

    OK_STATUSES = {"ok", "success"}
    samples = []
    with open(preds_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            status = obj.get("status")
            if status is not None and status not in OK_STATUSES:
                continue
            if not (
                obj.get("generated_image_path")
                or obj.get("output_image_path")
                or obj.get("image_path")
            ):
                continue
            samples.append(resolve_sample_paths(obj, data_root, run_dir, samples_index))

    # If the samples-file is a strict subset (e.g. samples_500.jsonl), use it
    # as a whitelist: only judge predictions whose sample_id is in that file.
    if samples_index:
        before = len(samples)
        samples = [s for s in samples if str(s.get("sample_id", "")) in samples_index]
        if args.verbose and before != len(samples):
            print(f"Filtered to {len(samples)}/{before} samples present in samples-file",
                  flush=True)

    if args.subtasks:
        samples = [s for s in samples if s.get("subtask") in args.subtasks]

    if args.limit:
        samples = samples[: args.limit]

    print(f"Scoring {len(samples)} samples with {args.n_runs} judge runs each "
          f"(model={args.judge_model}, workers={args.workers})", flush=True)

    # ── Load already-scored sample IDs ───────────────────────────────────
    done_ids: set[str] = set()
    out_path = Path(args.output)
    if args.skip_existing and out_path.exists():
        with open(out_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if obj.get("n_runs_ok", 0) > 0:
                    done_ids.add(obj.get("sample_id", ""))
        print(f"Resuming: {len(done_ids)} already scored", flush=True)
        samples = [s for s in samples if s.get("sample_id", "") not in done_ids]

    if not samples:
        print("Nothing to score.", flush=True)
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    write_mode = "a" if (args.skip_existing and out_path.exists()) else "w"
    out_file = open(out_path, write_mode, encoding="utf-8")

    counters = {"ok": 0, "error": 0}
    counter_lock = threading.Lock()

    def process(sample: dict) -> None:
        sid = sample.get("sample_id", "?")
        result = score_sample(
            sample, rubrics, args.n_runs,
            args.judge_model, args.judge_provider,
            args.temperature, args.verbose,
        )
        record = {
            "sample_id": sid,
            "subtask": sample.get("subtask", ""),
            "family": sample.get("family", sample.get("main_family", "")),
            "generated_image_path": (
                sample.get("generated_image_path") or sample.get("output_image_path", "")
            ),
            "ground_truth_image_path": (
                sample.get("ground_truth_image_path") or sample.get("target_image_path", "")
            ),
            **result,
        }
        with write_lock:
            out_file.write(json.dumps(record) + "\n")
            out_file.flush()
        with counter_lock:
            if "error" in result:
                counters["error"] += 1
            else:
                counters["ok"] += 1
            total = counters["ok"] + counters["error"]
            if total % 10 == 0 or total == len(samples):
                print(f"  [{total}/{len(samples)}] ok={counters['ok']} err={counters['error']}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(process, s) for s in samples]
        for _ in as_completed(futures):
            pass

    out_file.close()
    print(f"\nDone. {counters['ok']} scored, {counters['error']} errors → {out_path}", flush=True)

    # ── Aggregate report ──────────────────────────────────────────────────
    # For every (sub)group we report mean + variance + std across samples on
    # both the native 0–5 scale (`mean_composite`) and the 0–100 scale
    # (`score_0_100 = mean × 20`). Per-dimension means are also recorded.
    by_subtask: dict[str, list[dict]] = {}
    by_family: dict[str, list[dict]] = {}
    all_records: list[dict] = []
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("n_runs_ok", 0) == 0:
                continue
            all_records.append(obj)
            by_subtask.setdefault(obj.get("subtask", "unknown"), []).append(obj)
            by_family.setdefault(obj.get("family", "unknown"), []).append(obj)

    def _summarize(records: list[dict]) -> dict:
        if not records:
            return {"n": 0}
        composites = [r["mean_composite"] for r in records]
        mean_c = statistics.mean(composites)
        var_c = statistics.variance(composites) if len(composites) > 1 else 0.0
        std_c = statistics.stdev(composites) if len(composites) > 1 else 0.0
        out = {
            "n": len(records),
            "mean_composite": mean_c,
            "var_composite": var_c,
            "std_composite": std_c,
            "score_0_100": mean_c * 20,
            "score_0_100_std": std_c * 20,
        }
        for d in DIMENSIONS:
            key = f"mean_{d}"
            vals = [r.get(key) for r in records if r.get(key) is not None]
            if vals:
                out[key] = statistics.mean(vals)
                out[f"std_{d}"] = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return out

    summary = {
        "predictions": str(preds_path),
        "judge_scores": str(out_path),
        "judge_model": args.judge_model,
        "judge_provider": args.judge_provider,
        "n_runs_per_sample": args.n_runs,
        "n_samples_scored": len(all_records),
        "n_samples_failed": counters["error"],
        "weights": WEIGHTS,
        "overall": _summarize(all_records),
        "by_subtask": {k: _summarize(v) for k, v in sorted(by_subtask.items())},
        "by_family": {k: _summarize(v) for k, v in sorted(by_family.items())},
    }

    summary_path = out_path.with_name(out_path.stem + "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written → {summary_path}", flush=True)

    print("\n=== Per-subtask (score on 0–100, std across samples) ===")
    for st, s in summary["by_subtask"].items():
        print(f"  {st:35s}  n={s['n']:4d}  mean={s['score_0_100']:5.1f}  std={s['score_0_100_std']:5.1f}")

    print("\n=== Per-family ===")
    for fam, s in summary["by_family"].items():
        print(f"  {fam:35s}  n={s['n']:4d}  mean={s['score_0_100']:5.1f}  std={s['score_0_100_std']:5.1f}")

    if all_records:
        s = summary["overall"]
        print(f"\n  {'OVERALL':35s}  n={s['n']:4d}  mean={s['score_0_100']:5.1f}  std={s['score_0_100_std']:5.1f}")


if __name__ == "__main__":
    main()
