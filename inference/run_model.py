"""
RIG-Bench generation runner.

Loads samples.jsonl, calls a pluggable model adapter to generate one image
per sample, and saves images + per-sample metadata for downstream evaluation.

The adapter is selected by --model NAME, which dynamically imports
`<NAME>/infer.py` from the same directory as this script. Adapters for every
model evaluated in the paper ship in this directory (see inference/README.md).

Prompts
-------
The text given to the model is the paper's evaluation prompt, not the short
`input.text` of samples.jsonl: a per-task prompt template
(inference/prompts/templates.json, keyed by prompt_id) followed by the
sample's original task description (inference/prompts/sample_prompts.jsonl).
These are exactly the prompts used for every generation run in the paper.

To add a model, create `inference/<NAME>/infer.py` exposing:

    MODEL_INFO: dict
        {"name": str, "version": str}

    def load(device_map="auto", **kwargs) -> Any:
        Called once at startup.  Return any state object (model handle,
        pipeline, config dict, …).

    def generate(state, inputs: dict, sample_id: str = "", **kwargs)
            -> tuple[PIL.Image, dict]:
        `inputs` contains:
            "prompt"      : str        — the task's prompt template
            "sample_text" : str | None — the sample's task description
            "test_images" : list[PIL.Image] — input.images, in order
            "examples"    : list[{"input_images": [...], "output_images": [...]}]
            "contents"    : list — the same information as one ordered mix of
                                   str and PIL.Image, ready for interleaved
                                   multimodal APIs:
                                     [intro_text?, *example_blocks?, separator?,
                                      *test_images, prompt,
                                      "Task description:\\n<sample_text>"?]
        Return (generated_image, extra_metadata_dict).

Usage
-----
    # Full run:
    python inference/run_model.py --model <name> --run-name my_run

    # Parallel SLURM array (4 shards):
    python inference/run_model.py --model <name> --run-name my_run \\
        --shard-id $SLURM_ARRAY_TASK_ID --num-shards 4

    # Resume after interruption:
    python inference/run_model.py --model <name> --run-name my_run \\
        --skip-existing

    # Exact paper settings per model: see inference/README.md.

Output layout
-------------
    outputs/<run_name>/
        metadata.jsonl          one record per sample
        summary.json            counts / run info
        images/<sample_id>.png  generated images
        error/<sample_id>.txt   traceback for failed samples
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

_INFERENCE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _INFERENCE_DIR.parent
PROMPTS_DIR = _INFERENCE_DIR / "prompts"
if str(_INFERENCE_DIR) not in sys.path:
    sys.path.insert(0, str(_INFERENCE_DIR))

SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._+-]")


def load_samples(data_root: Path, samples_file: str = "samples.jsonl") -> list[dict]:
    path = data_root / samples_file
    if not path.exists():
        raise FileNotFoundError(f"samples file not found: {path}")
    samples = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples


def resolve_image(data_root: Path, path_str: str) -> Optional[Path]:
    p = data_root / path_str
    return p if p.exists() else None


def load_prompts(prompts_dir: Path = PROMPTS_DIR) -> dict[str, dict]:
    """Return {sample_id: {"prompt_id", "prompt", "sample_text"}}.

    `prompt` is the per-task template used in the paper; `sample_text` is the
    sample's original task description (None when the source has none).
    """
    templates = json.loads((prompts_dir / "templates.json").read_text(encoding="utf-8"))
    table: dict[str, dict] = {}
    with (prompts_dir / "sample_prompts.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            table[row["sample_id"]] = {
                "prompt_id":   row["prompt_id"],
                "prompt":      templates[row["prompt_id"]],
                "sample_text": row.get("sample_text"),
            }
    return table


def build_bench_inputs(sample: dict, data_root: Path, prompt_entry: dict) -> dict:
    """Build the inputs dict passed to every model adapter.

    The structured fields (prompt / sample_text / test_images / examples) are
    what the paper's open-model adapters consume. `contents` carries the same
    information in the order of the paper's Gemini runs:
      1. (if examples) intro text + per-example images with separators
      2. separator marking end of examples / start of test input
      3. test input images
      4. prompt template
      5. "Task description:\\n<sample_text>" (if the sample has one)
    Image files that are missing on disk are skipped.
    """
    from PIL import Image as PILImage

    prompt = prompt_entry["prompt"]
    sample_text = prompt_entry.get("sample_text") or None

    def _load(rel: str) -> Optional[PILImage.Image]:
        p = resolve_image(data_root, rel)
        if p is None:
            return None
        try:
            return PILImage.open(p).convert("RGB")
        except Exception:
            return None

    test_images = []
    for img_meta in (sample.get("input") or {}).get("images") or []:
        img = _load(img_meta.get("path", ""))
        if img is not None:
            test_images.append(img)

    examples = []
    for ex in (sample.get("input") or {}).get("examples") or []:
        in_imgs  = [_load(rel) for rel in (ex.get("input_images") or [])]
        out_imgs = [_load(rel) for rel in (ex.get("output_images") or [])]
        examples.append({
            "input_images":  [i for i in in_imgs if i is not None],
            "output_images": [i for i in out_imgs if i is not None],
        })

    contents: list = []
    if examples:
        contents.append(
            f"Below are {len(examples)} demonstration input-output pair(s) "
            "showing the transformation rule:"
        )
        for ei, ex in enumerate(examples, start=1):
            contents.append(f"--- Example {ei} input ---")
            contents.extend(ex["input_images"])
            contents.append(f"--- Example {ei} output ---")
            contents.extend(ex["output_images"])
        contents.append(
            "=== End of examples. The following is the TEST INPUT. "
            "Apply the same rule and generate the corresponding output image. ==="
        )
    contents.extend(test_images)
    contents.append(prompt)
    if sample_text:
        contents.append(f"Task description:\n{sample_text}")

    return {
        "prompt":      prompt,
        "sample_text": sample_text,
        "test_images": test_images,
        "examples":    examples,
        "contents":    contents,
    }


def load_generator(model_name: str):
    try:
        return importlib.import_module(f"{model_name}.infer")
    except ModuleNotFoundError as e:
        raise SystemExit(
            f"No adapter found at inference/{model_name}/infer.py "
            f"(import error: {e}). Create inference/{model_name}/infer.py "
            f"with load() and generate() functions."
        )


def safe_filename(sid: str) -> str:
    return SAFE_FILENAME.sub("_", sid)


def run_one(
    sample: dict,
    data_root: Path,
    images_dir: Path,
    err_dir: Path,
    state: Any,
    generator_module,
    extra_kwargs: dict,
    prompt_entry: dict,
) -> dict:
    sid = sample["sample_id"]
    fname = safe_filename(sid) + ".png"
    image_path = images_dir / fname

    target_ref = (sample.get("output") or {}).get("target_image")
    model_info = getattr(generator_module, "MODEL_INFO", {}) or {}

    n_test_images = len((sample.get("input") or {}).get("images") or [])
    n_examples    = len((sample.get("input") or {}).get("examples") or [])

    record: dict = {
        "sample_id":       sid,
        "main_family":     sample.get("main_family"),
        "subtask":         sample.get("subtask"),
        "prompt_id":       prompt_entry["prompt_id"],
        "prompt":          prompt_entry["prompt"],
        "sample_text":     prompt_entry.get("sample_text") or None,
        "n_test_images":   n_test_images,
        "n_examples":      n_examples,
        "image_path":      f"images/{fname}",
        "target_image_ref": target_ref,
        "model":           model_info.get("name", generator_module.__name__),
        "model_version":   model_info.get("version"),
        "extra_kwargs":    extra_kwargs,
        "generation_time_sec": None,
        "image_size":      None,
        "status":          "pending",
        "error":           None,
        "timestamp":       datetime.now(timezone.utc).isoformat(),
    }

    try:
        inputs = build_bench_inputs(sample, data_root, prompt_entry)
    except Exception as e:
        record["status"] = "error"
        record["error"] = f"input build failed: {e!r}"
        (err_dir / f"{safe_filename(sid)}.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        return record

    if not inputs["prompt"]:
        record["status"] = "skipped"
        record["error"] = "empty prompt"
        return record

    record["n_total_input_images"] = (
        len(inputs["test_images"])
        + sum(len(ex["input_images"]) + len(ex["output_images"])
              for ex in inputs["examples"])
    )

    t0 = time.time()
    try:
        result = generator_module.generate(
            state, inputs=inputs, sample_id=sid, **extra_kwargs,
        )
    except Exception as e:
        record["status"] = "error"
        record["error"] = repr(e)
        record["generation_time_sec"] = round(time.time() - t0, 3)
        (err_dir / f"{safe_filename(sid)}.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        return record

    record["generation_time_sec"] = round(time.time() - t0, 3)

    if isinstance(result, tuple):
        image, extra_meta = result
    else:
        image, extra_meta = result, {}

    record["image_size"] = list(image.size)
    for k, v in (extra_meta or {}).items():
        if k not in record:
            record[k] = v

    image.save(image_path)
    record["status"] = "success"
    return record


def load_done_set(metadata_path: Path) -> set[str]:
    """Return sample_ids that already have status='success' and a saved image."""
    done: set[str] = set()
    if not metadata_path.exists():
        return done
    run_dir = metadata_path.parent
    with metadata_path.open(encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("status") == "success":
                ip = r.get("image_path")
                if ip and (run_dir / ip).exists():
                    done.add(r["sample_id"])
    return done


def main():
    ap = argparse.ArgumentParser(description="RIG-Bench generation runner.")
    ap.add_argument("--model", required=True,
                    help="Adapter name; loads inference/<MODEL>/infer.py")
    ap.add_argument("--data-root", type=Path, default=Path("data/RIG-Bench"))
    ap.add_argument("--samples-file", type=str, default="samples.jsonl")
    ap.add_argument("--output-root", type=Path, default=Path("outputs"))
    ap.add_argument("--run-name", type=str, default=None,
                    help="Output subdirectory name (default: <model>_<timestamp>)")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most N samples (useful for smoke tests)")
    ap.add_argument("--filter-subtask", type=str, default=None)
    ap.add_argument("--filter-main-family", type=str, default=None)
    ap.add_argument("--exclude-main-family", type=str, default=None,
                    help="Drop one task family (the paper's video models "
                         "skip 'Concept-based', see inference/README.md)")
    ap.add_argument("--shard-id", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1,
                    help="Split dataset into N shards (for SLURM array jobs)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Resume: skip samples already generated successfully")
    ap.add_argument("--device-map", type=str, default="auto")
    ap.add_argument("--extra-kwargs", type=str, default="{}",
                    help="JSON dict forwarded to adapter.generate()")
    args = ap.parse_args()

    extra_kwargs = json.loads(args.extra_kwargs)

    samples = load_samples(args.data_root, args.samples_file)
    print(f"Loaded {len(samples)} samples")

    if args.filter_main_family:
        samples = [s for s in samples if s.get("main_family") == args.filter_main_family]
        print(f"  filter main_family={args.filter_main_family!r}: {len(samples)}")
    if args.filter_subtask:
        samples = [s for s in samples if s.get("subtask") == args.filter_subtask]
        print(f"  filter subtask={args.filter_subtask!r}: {len(samples)}")
    if args.exclude_main_family:
        samples = [s for s in samples if s.get("main_family") != args.exclude_main_family]
        print(f"  exclude main_family={args.exclude_main_family!r}: {len(samples)}")
    if args.num_shards > 1:
        samples = samples[args.shard_id :: args.num_shards]
        print(f"  shard {args.shard_id}/{args.num_shards}: {len(samples)}")
    if args.limit:
        samples = samples[: args.limit]
        print(f"  limit {args.limit}: {len(samples)}")

    prompts = load_prompts()
    missing = [s["sample_id"] for s in samples if s["sample_id"] not in prompts]
    if missing:
        raise SystemExit(
            f"{len(missing)} sample(s) have no entry in {PROMPTS_DIR}/sample_prompts.jsonl "
            f"(first: {missing[:3]})"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{args.model}_{ts}"
    if args.num_shards > 1:
        run_name = f"{run_name}_shard{args.shard_id}of{args.num_shards}"

    run_dir    = args.output_root / run_name
    images_dir = run_dir / "images"
    err_dir    = run_dir / "error"
    images_dir.mkdir(parents=True, exist_ok=True)
    err_dir.mkdir(exist_ok=True)
    metadata_path = run_dir / "metadata.jsonl"

    (run_dir / "run_config.json").write_text(json.dumps({
        "run_name":          run_name,
        "model":             args.model,
        "data_root":         str(args.data_root),
        "num_samples":       len(samples),
        "filter_main_family": args.filter_main_family,
        "exclude_main_family": args.exclude_main_family,
        "filter_subtask":    args.filter_subtask,
        "shard_id":          args.shard_id,
        "num_shards":        args.num_shards,
        "extra_kwargs":      extra_kwargs,
        "started_at":        datetime.now(timezone.utc).isoformat(),
    }, indent=2), encoding="utf-8")

    done: set[str] = set()
    file_mode = "w"
    if args.skip_existing:
        done = load_done_set(metadata_path)
        file_mode = "a"
        print(f"Resuming: {len(done)} already done.")

    todo = [s for s in samples if s["sample_id"] not in done]
    print(f"Running {len(todo)} samples (skipping {len(done)}).")

    print(f"Loading adapter: inference/{args.model}/infer.py …")
    gen   = load_generator(args.model)
    state = gen.load(device_map=args.device_map) if hasattr(gen, "load") else None
    if isinstance(state, dict):
        state.setdefault("run_dir", str(run_dir))

    n_total = len(todo)
    counts  = {"success": 0, "skipped": 0, "error": 0}

    with metadata_path.open(file_mode, encoding="utf-8") as mf:
        for i, sample in enumerate(todo, start=1):
            rec = run_one(
                sample=sample,
                data_root=args.data_root,
                images_dir=images_dir,
                err_dir=err_dir,
                state=state,
                generator_module=gen,
                extra_kwargs=extra_kwargs,
                prompt_entry=prompts[sample["sample_id"]],
            )
            mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
            mf.flush()
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1

            sym = {"success": "ok", "skipped": "--", "error": "ER"}.get(rec["status"], "??")
            tt  = f"{rec['generation_time_sec']:.2f}s" if rec.get("generation_time_sec") else "  -  "
            sub = (rec.get("subtask") or "?")[:28]
            print(f"[{i:04d}/{n_total:04d}] {rec['sample_id']:<20} {sym}  {sub:<30}  {tt}")

    summary = {
        "run_name":      run_name,
        "model":         args.model,
        "model_version": getattr(gen, "MODEL_INFO", {}).get("version") if gen else None,
        "total":         len(todo),
        "completed_at":  datetime.now(timezone.utc).isoformat(),
        **counts,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n--- Summary ---")
    print(f"  Run dir : {run_dir}")
    print(f"  Total   : {len(todo)}")
    print(f"  Success : {counts['success']}")
    print(f"  Skipped : {counts['skipped']}")
    print(f"  Error   : {counts['error']}")


if __name__ == "__main__":
    main()
