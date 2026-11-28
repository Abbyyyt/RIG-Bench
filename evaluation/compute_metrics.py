"""
Compute FID / DINO / CLIP-I / LPIPS for one model run, reading both the
ground-truth bench and the model outputs directly from the local filesystem
(no HF download).

Pipeline:
  1. Read samples.jsonl from --data-root (default: ../data/RIG-Bench).
  2. Read metadata.jsonl + images/ from <outputs-root>/<model-run>/
     (default outputs-root: ../outputs).
  3. Match generated <-> ground-truth (`output.target_image`) by `sample_id`.
  4. Per-sample DINO / CLIP-I / LPIPS.
  5. **Overall FID** only (set-level, InceptionV3 2048-d via torchmetrics).
  6. Write predictions.jsonl + summary.json under <output-root>/<run-name>/.

Expected layouts:
    --data-root/                   (default: <project>/data/RIG-Bench)
        samples.jsonl
        images/merged_images/<dataset>/<sample_id>/<file>.{png,jpg,jpeg}

    --outputs-root/<model-run>/    (default: <project>/outputs)
        metadata.jsonl
        images/<sample_id>.png

Required packages (install once):
    pip install torch torchvision transformers lpips "torchmetrics[image]" pillow

Usage:
    python evaluation/compute_metrics.py --model-run <run_name> --device cuda:0
    python evaluation/compute_metrics.py --model-run <run_name> --limit 50
    python evaluation/compute_metrics.py --model-run <run_name> --skip-existing
    python evaluation/compute_metrics.py --model-run <run_name> --no-fid   # skip FID
"""
from __future__ import annotations

import argparse
import json
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional


# ══════════════════════════════════════════════════════════════════════════════
# Defaults — resolve to project-local paths so no machine-specific paths leak
# into the script. Override on the command line if your layout differs.
# ══════════════════════════════════════════════════════════════════════════════

_HERE = Path(__file__).parent.resolve()
_PROJECT_ROOT = _HERE.parent  # repo root

DEFAULT_DATA_ROOT = _PROJECT_ROOT / "data" / "RIG-Bench"
DEFAULT_OUTPUTS_ROOT = _PROJECT_ROOT / "outputs"
DEFAULT_OUTPUT_ROOT = _HERE / "image_metric_runs"


# ══════════════════════════════════════════════════════════════════════════════
# Per-sample metric bundle (DINO / CLIP-I / LPIPS)
# ══════════════════════════════════════════════════════════════════════════════

class MetricBundle:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._dino_proc = None
        self._dino_model = None
        self._clip_proc = None
        self._clip_model = None
        self._lpips_fn = None
        self._available = {"dino": True, "clip_i": True, "lpips": True}
        self._lock = threading.Lock()

    def warmup(self) -> None:
        self._ensure_dino()
        self._ensure_clip()
        self._ensure_lpips()

    # ── DINO ──────────────────────────────────────────────────────────────────
    def _ensure_dino(self) -> bool:
        if not self._available["dino"]:
            return False
        if self._dino_model is None:
            try:
                from transformers import AutoImageProcessor, AutoModel
                self._dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
                self._dino_model = AutoModel.from_pretrained("facebook/dinov2-base")
                self._dino_model.eval().to(self.device)
                print("[metrics] DINOv2 loaded.")
            except Exception as e:
                print(f"[metrics] DINOv2 unavailable: {e}")
                self._available["dino"] = False
                return False
        return True

    def dino_sim(self, img1, img2) -> Optional[float]:
        if not self._ensure_dino():
            return None
        try:
            import torch
            import torch.nn.functional as F

            def feat(img):
                inp = self._dino_proc(images=img.convert("RGB"), return_tensors="pt")
                inp = {k: v.to(self.device) for k, v in inp.items()}
                with torch.no_grad():
                    out = self._dino_model(**inp)
                return F.normalize(out.last_hidden_state[:, 0], dim=-1)

            f1, f2 = feat(img1), feat(img2)
            return (f1 * f2).sum().item()
        except Exception as e:
            print(f"[metrics] DINO error: {e}")
            return None

    # ── CLIP-I ────────────────────────────────────────────────────────────────
    def _ensure_clip(self) -> bool:
        if not self._available["clip_i"]:
            return False
        if self._clip_model is None:
            try:
                from transformers import CLIPProcessor, CLIPModel
                self._clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
                self._clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
                self._clip_model.eval().to(self.device)
                print("[metrics] CLIP loaded.")
            except Exception as e:
                print(f"[metrics] CLIP unavailable: {e}")
                self._available["clip_i"] = False
                return False
        return True

    def clip_i_sim(self, img1, img2) -> Optional[float]:
        if not self._ensure_clip():
            return None
        try:
            import torch
            import torch.nn.functional as F

            def feat(img):
                inp = self._clip_proc(images=img.convert("RGB"), return_tensors="pt")
                pixel_values = inp["pixel_values"].to(self.device)
                with torch.no_grad():
                    # transformers 5.x changed CLIPModel.get_image_features to
                    # return a BaseModelOutputWithPooling instead of a Tensor.
                    # Going through vision_model + visual_projection is stable
                    # across 4.x and 5.x.
                    vision_out = self._clip_model.vision_model(pixel_values=pixel_values)
                    pooled = vision_out.pooler_output
                    f = self._clip_model.visual_projection(pooled)
                return F.normalize(f, dim=-1)

            f1, f2 = feat(img1), feat(img2)
            return (f1 * f2).sum().item()
        except Exception as e:
            print(f"[metrics] CLIP error: {e}")
            return None

    # ── LPIPS ─────────────────────────────────────────────────────────────────
    def _ensure_lpips(self) -> bool:
        if not self._available["lpips"]:
            return False
        if self._lpips_fn is None:
            try:
                import lpips as _lpips
                self._lpips_fn = _lpips.LPIPS(net="alex", verbose=False).to(self.device)
                print("[metrics] LPIPS loaded.")
            except Exception as e:
                print(f"[metrics] LPIPS unavailable: {e}")
                self._available["lpips"] = False
                return False
        return True

    def lpips_dist(self, img1, img2) -> Optional[float]:
        if not self._ensure_lpips():
            return None
        try:
            import torch
            import numpy as np

            def to_t(img):
                arr = np.asarray(img.convert("RGB").resize((256, 256)), dtype=np.float32) / 127.5 - 1.0
                return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)

            t1, t2 = to_t(img1), to_t(img2)
            with torch.no_grad():
                d = self._lpips_fn(t1, t2)
            return float(d.mean().item())
        except Exception as e:
            print(f"[metrics] LPIPS error: {e}")
            return None

    # ── Combined ──────────────────────────────────────────────────────────────
    def compute(self, gen_path: Path, target_path: Path) -> dict:
        if not gen_path.exists() or not target_path.exists():
            return {"dino": None, "clip_i": None, "lpips": None}
        try:
            from PIL import Image
            gen = Image.open(gen_path)
            target = Image.open(target_path)
        except Exception as e:
            print(f"[metrics] image load error: {e}")
            return {"dino": None, "clip_i": None, "lpips": None}
        with self._lock:
            return {
                "dino": self.dino_sim(gen, target),
                "clip_i": self.clip_i_sim(gen, target),
                "lpips": self.lpips_dist(gen, target),
            }


# ══════════════════════════════════════════════════════════════════════════════
# FID — set-level metric, computed once per group (overall + by subtask, ...)
# Uses torchmetrics' FrechetInceptionDistance with InceptionV3 (2048-d pool).
# ══════════════════════════════════════════════════════════════════════════════

class FidComputer:
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self._available = True

    def _new_metric(self):
        from torchmetrics.image.fid import FrechetInceptionDistance
        # `normalize=True` lets us pass float images in [0, 1].
        return FrechetInceptionDistance(feature=2048, normalize=True).to(self.device)

    @staticmethod
    def _to_tensor(path: Path):
        """Load image -> resized 299x299 uint8 tensor in [0, 1] float."""
        import numpy as np
        import torch
        from PIL import Image
        img = Image.open(path).convert("RGB").resize((299, 299))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        # CHW float in [0, 1]
        return torch.from_numpy(arr).permute(2, 0, 1)

    def compute(self, pairs: list[tuple[Path, Path]]) -> Optional[float]:
        """pairs is a list of (generated_path, target_path)."""
        if not self._available or not pairs:
            return None
        # FID is unstable / undefined for very small sets; skip if < 2 samples.
        if len(pairs) < 2:
            return None
        try:
            import torch
            metric = self._new_metric()
            # Stream batches to keep memory bounded.
            batch_size = 16
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start: start + batch_size]
                gen_batch, real_batch = [], []
                for gp, tp in chunk:
                    try:
                        gen_batch.append(self._to_tensor(gp))
                        real_batch.append(self._to_tensor(tp))
                    except Exception as e:
                        print(f"[fid] skip pair {gp.name}: {e}")
                if not gen_batch:
                    continue
                gen_t = torch.stack(gen_batch).to(self.device)
                real_t = torch.stack(real_batch).to(self.device)
                metric.update(real_t, real=True)
                metric.update(gen_t, real=False)
            return float(metric.compute().item())
        except Exception as e:
            print(f"[fid] error: {e}")
            return None


# ══════════════════════════════════════════════════════════════════════════════
# Aggregation
# ══════════════════════════════════════════════════════════════════════════════

def _mean(vals: list[Optional[float]]) -> Optional[float]:
    clean = [v for v in vals if v is not None]
    return sum(clean) / len(clean) if clean else None


def aggregate(records: list[dict], pairs_by_group: dict,
              fid_computer: Optional[FidComputer]) -> dict:
    ok = [r for r in records if r.get("status") == "ok"]

    def group_stats(key_fn) -> dict:
        all_buckets: dict[str, list[dict]] = defaultdict(list)
        ok_buckets: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            all_buckets[key_fn(r)].append(r)
        for r in ok:
            ok_buckets[key_fn(r)].append(r)

        out: dict[str, dict] = {}
        for k in sorted(all_buckets.keys()):
            rs_ok = ok_buckets.get(k, [])
            out[k] = {
                "n_total": len(all_buckets[k]),
                "n_ok": len(rs_ok),
                "dino_mean": _mean([r["metrics"]["dino"] for r in rs_ok]),
                "clip_i_mean": _mean([r["metrics"]["clip_i"] for r in rs_ok]),
                "lpips_mean": _mean([r["metrics"]["lpips"] for r in rs_ok]),
                "fid": None,
            }
        return out

    summary: dict = {
        "total": len(records),
        "n_ok": len(ok),
        "n_error": sum(1 for r in records if r.get("status") == "error"),
        "n_missing_target": sum(1 for r in records if r.get("status") == "missing_target"),
        "n_missing_gen": sum(1 for r in records if r.get("status") == "missing_gen"),
        "overall": {
            "dino_mean": _mean([r["metrics"]["dino"] for r in ok]),
            "clip_i_mean": _mean([r["metrics"]["clip_i"] for r in ok]),
            "lpips_mean": _mean([r["metrics"]["lpips"] for r in ok]),
            "fid": None,
        },
        "by_main_family": group_stats(lambda r: r.get("main_family") or "?"),
        "by_subtask": group_stats(lambda r: r.get("subtask") or "?"),
        "by_prompt_id": group_stats(lambda r: r.get("prompt_id") or "?"),
    }

    if fid_computer is None:
        return summary

    # ── FID: overall + by_main_family + by_subtask ──────────────────────────
    # FID needs many samples to be statistically stable (literature uses 10k+);
    # per-prompt buckets are often <100 samples → skipped to avoid noise.
    overall_pairs = pairs_by_group.get("__overall__", [])
    if overall_pairs:
        print(f"[fid] overall n={len(overall_pairs)} ...")
        summary["overall"]["fid"] = fid_computer.compute(overall_pairs)
        print(f"[fid] overall FID = {summary['overall']['fid']}")

    for group_name in ("by_main_family", "by_subtask"):
        for k in summary[group_name]:
            pairs = pairs_by_group.get((group_name, k), [])
            if len(pairs) >= 2:
                fid = fid_computer.compute(pairs)
                summary[group_name][k]["fid"] = fid
                print(f"[fid] {group_name}/{k}: n={len(pairs)} FID={fid}")

    return summary


# ══════════════════════════════════════════════════════════════════════════════
# Data loaders
# ══════════════════════════════════════════════════════════════════════════════

def load_target_index(samples_path: Path, dataset_root: Path) -> dict[str, dict]:
    """sample_id -> {target_path, main_family, subtask, prompt_id, task_dataset}.

    `dataset_root` is the local root containing the `images/` tree. Target
    image paths in samples.jsonl are relative to that root.
    """
    out: dict[str, dict] = {}
    with samples_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            s = json.loads(line)
            sid = s.get("sample_id")
            if not sid:
                continue
            target_rel = (s.get("output") or {}).get("target_image")
            target_abs = str(dataset_root / target_rel) if target_rel else None
            out[str(sid)] = {
                "target_image_path": target_abs,
                "main_family": s.get("main_family"),
                "subtask": s.get("subtask"),
                "prompt_id": s.get("prompt_id"),
                "task_dataset": s.get("task_dataset"),
                "task_category": s.get("task_category"),
            }
    return out


def resolve_source_dataset(data_root: Path) -> Path:
    """Validate the local ground-truth bench dir. Returns the dataset root."""
    data_root = data_root.expanduser().resolve()
    samples = data_root / "samples.jsonl"
    if not samples.exists():
        raise SystemExit(
            f"samples.jsonl not found under data-root: {samples}\n"
            f"  pass --data-root <dir> pointing at the RIG-Bench dataset."
        )
    return data_root


def resolve_model_run(outputs_root: Path, model_run: str) -> Path:
    """Validate the local model-run dir. Returns the run dir
    (containing images/ + metadata.jsonl)."""
    outputs_root = outputs_root.expanduser().resolve()
    run_dir = outputs_root / model_run
    if not run_dir.exists():
        raise SystemExit(
            f"Model run not found: {run_dir}\n"
            f"  pass --outputs-root <dir> and --model-run <subdir>."
        )
    if not (run_dir / "images").exists() and not (run_dir / "metadata.jsonl").exists():
        raise SystemExit(
            f"Run dir has neither images/ nor metadata.jsonl: {run_dir}"
        )
    return run_dir


def load_generated_index(model_run_dir: Path) -> dict[str, Path]:
    """sample_id -> generated image absolute path. Reads metadata.jsonl when
    available, falls back to scanning images/ by filename stem."""
    out: dict[str, Path] = {}
    meta_path = model_run_dir / "metadata.jsonl"
    img_dir = model_run_dir / "images"

    if meta_path.exists():
        with meta_path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = r.get("sample_id")
                rel = r.get("image_path")
                if not sid or not rel:
                    continue
                p = (model_run_dir / rel)
                if p.exists():
                    out[str(sid)] = p

    if not out and img_dir.exists():
        # Fallback: filename stem == sample_id.
        for p in img_dir.iterdir():
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
                out[p.stem] = p

    return out


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Compute FID / DINO / CLIP-I / LPIPS for a model run on RIG-Bench."
    )
    ap.add_argument("--model-run", required=True, type=str,
                    help="Subfolder name under --outputs-root containing "
                         "metadata.jsonl + images/ from a generation run.")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                    help=f"RIG-Bench dataset dir containing samples.jsonl "
                         f"and images/ (default: {DEFAULT_DATA_ROOT}).")
    ap.add_argument("--outputs-root", type=Path, default=DEFAULT_OUTPUTS_ROOT,
                    help=f"Parent dir holding model-run subfolders "
                         f"(default: {DEFAULT_OUTPUTS_ROOT}).")
    ap.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT,
                    help="Local dir for predictions.jsonl + summary.json.")
    ap.add_argument("--run-name", type=str, default=None,
                    help="Output sub-folder name. Defaults to --model-run.")
    ap.add_argument("--device", type=str, default="cpu",
                    help="Torch device for metric models (e.g. cuda:0, cpu).")
    ap.add_argument("--limit", type=int, default=None,
                    help="Process at most this many samples (for smoke tests).")
    ap.add_argument("--filter-subtask", type=str, default=None)
    ap.add_argument("--filter-prompt-id", type=str, default=None)
    ap.add_argument("--skip-existing", action="store_true",
                    help="Resume: skip sample_ids already recorded as 'ok'.")
    ap.add_argument("--no-fid", action="store_true",
                    help="Skip FID (saves InceptionV3 download + a few GB of RAM).")
    ap.add_argument("--no-pairwise", action="store_true",
                    help="Skip per-sample DINO/CLIP/LPIPS (compute only FID).")
    args = ap.parse_args()

    # ── Locate source dataset and model-run on local fs ──────────────────────
    dataset_root = resolve_source_dataset(args.data_root)
    samples_path = dataset_root / "samples.jsonl"
    model_run_dir = resolve_model_run(args.outputs_root, args.model_run)
    run_name = args.run_name or args.model_run

    print(f"Source bench : {dataset_root}")
    print(f"Model run    : {model_run_dir}")
    print(f"Run name     : {run_name}")

    # ── Build sample_id -> {gen, target, taxonomy} index ─────────────────────
    targets = load_target_index(samples_path, dataset_root)
    generated = load_generated_index(model_run_dir)
    print(f"Targets in samples.jsonl : {len(targets)}")
    print(f"Generated images found    : {len(generated)}")

    # Score against the run's intended dataset, including samples for which
    # generation failed. Respect the generation runner's task-family filters so
    # unsupported video-model tasks are not reported as missing generations.
    sample_ids = list(targets)
    run_config_path = model_run_dir / "run_config.json"
    if run_config_path.exists():
        run_config = json.loads(run_config_path.read_text(encoding="utf-8"))
        if run_config.get("filter_main_family"):
            sample_ids = [sid for sid in sample_ids
                          if targets[sid].get("main_family") == run_config["filter_main_family"]]
        if run_config.get("filter_subtask"):
            sample_ids = [sid for sid in sample_ids
                          if targets[sid].get("subtask") == run_config["filter_subtask"]]
        if run_config.get("exclude_main_family"):
            sample_ids = [sid for sid in sample_ids
                          if targets[sid].get("main_family") != run_config["exclude_main_family"]]
        if run_config.get("num_shards", 1) > 1:
            sample_ids = sample_ids[run_config["shard_id"]::run_config["num_shards"]]
        if run_config.get("num_samples") is not None:
            sample_ids = sample_ids[:run_config["num_samples"]]
    if args.filter_subtask:
        sample_ids = [sid for sid in sample_ids if targets[sid].get("subtask") == args.filter_subtask]
    if args.filter_prompt_id:
        sample_ids = [sid for sid in sample_ids if targets[sid].get("prompt_id") == args.filter_prompt_id]
    if args.limit:
        sample_ids = sample_ids[: args.limit]
    sample_ids.sort()
    print(f"Samples to score          : {len(sample_ids)}")

    # ── Output dirs ──────────────────────────────────────────────────────────
    out_dir = args.output_root / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "predictions.jsonl"
    summary_path = out_dir / "summary.json"
    config_path = out_dir / "run_config.json"

    config_path.write_text(
        json.dumps({
            "run_name": run_name,
            "data_root": str(dataset_root),
            "outputs_root": str(args.outputs_root),
            "model_run": args.model_run,
            "model_run_dir": str(model_run_dir),
            "samples_path": str(samples_path),
            "device": args.device,
            "limit": args.limit,
            "filter_subtask": args.filter_subtask,
            "filter_prompt_id": args.filter_prompt_id,
            "no_fid": args.no_fid,
            "no_pairwise": args.no_pairwise,
            "started_at": datetime.now().isoformat(),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ── Resume support ───────────────────────────────────────────────────────
    # Keep one completed record per eligible sample. Incomplete/missing samples
    # are reevaluated, replacing their previous record instead of appending a
    # duplicate that would inflate the summary on later runs.
    completed: dict[str, dict] = {}
    if args.skip_existing and predictions_path.exists():
        with predictions_path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                sid = str(r.get("sample_id", ""))
                if sid in sample_ids and r.get("status") == "ok":
                    completed[sid] = r
        print(f"Resuming — {len(completed)} samples already done.")

    todo_ids = [sid for sid in sample_ids if sid not in completed]

    # ── Per-sample metrics ───────────────────────────────────────────────────
    metric_bundle: Optional[MetricBundle] = None
    if not args.no_pairwise:
        metric_bundle = MetricBundle(device=args.device)
        print("Pre-loading per-sample metric models (DINO / CLIP / LPIPS) ...")
        metric_bundle.warmup()

    records: list[dict] = list(completed.values())
    pairs_by_group: dict = defaultdict(list)
    for r in records:
        gp = Path(r["generated_image_path"])
        tp = Path(r["target_image_path"])
        pair = (gp, tp)
        pairs_by_group["__overall__"].append(pair)
        pairs_by_group[("by_main_family", r.get("main_family") or "?")].append(pair)
        pairs_by_group[("by_subtask", r.get("subtask") or "?")].append(pair)

    mode = "w"
    with predictions_path.open(mode, encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        for i, sid in enumerate(todo_ids, start=1):
            tinfo = targets[sid]
            gen_path = generated.get(sid)
            target_path = Path(tinfo["target_image_path"]) if tinfo.get("target_image_path") else None

            rec: dict = {
                "sample_id": sid,
                "model_run": run_name,
                "main_family": tinfo.get("main_family"),
                "subtask": tinfo.get("subtask"),
                "prompt_id": tinfo.get("prompt_id"),
                "task_dataset": tinfo.get("task_dataset"),
                "generated_image_path": str(gen_path) if gen_path else None,
                "target_image_path": str(target_path) if target_path else None,
                "metrics": {"dino": None, "clip_i": None, "lpips": None},
                "status": "pending",
                "error": None,
                "created_at": datetime.now().isoformat(),
            }

            if gen_path is None or not gen_path.exists():
                rec["status"] = "missing_gen"
            elif target_path is None or not target_path.exists():
                rec["status"] = "missing_target"
            else:
                if metric_bundle is not None:
                    try:
                        rec["metrics"] = metric_bundle.compute(gen_path, target_path)
                    except Exception as e:
                        rec["status"] = "error"
                        rec["error"] = repr(e)
                if rec["status"] == "pending":
                    rec["status"] = "ok"
                    pair = (gen_path, target_path)
                    pairs_by_group["__overall__"].append(pair)
                    pairs_by_group[("by_main_family", rec["main_family"] or "?")].append(pair)
                    pairs_by_group[("by_subtask", rec["subtask"] or "?")].append(pair)

            records.append(rec)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

            m = rec["metrics"]
            dino_s = f"{m['dino']:.3f}" if m.get("dino") is not None else "   -"
            clip_s = f"{m['clip_i']:.3f}" if m.get("clip_i") is not None else "   -"
            lpips_s = f"{m['lpips']:.3f}" if m.get("lpips") is not None else "   -"
            print(f"[{i:04d}/{len(todo_ids):04d}] {sid:<40} "
                  f"{(rec.get('subtask') or '?'):<32} "
                  f"{rec['status']:<16} "
                  f"DINO={dino_s}  CLIP-I={clip_s}  LPIPS={lpips_s}")

    # ── FID + summary ────────────────────────────────────────────────────────
    fid_computer: Optional[FidComputer] = None
    if not args.no_fid:
        fid_computer = FidComputer(device=args.device)

    summary = aggregate(records, pairs_by_group, fid_computer)
    summary["run_name"] = run_name
    summary["model_run_dir"] = str(model_run_dir)
    summary["completed_at"] = datetime.now().isoformat()

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    overall = summary.get("overall", {})
    print("\n── Summary ──────────────────────────────────────────")
    print(f"  Total            : {summary['total']}")
    print(f"  OK               : {summary['n_ok']}")
    print(f"  Missing target   : {summary['n_missing_target']}")
    print(f"  Missing generated: {summary['n_missing_gen']}")
    print(f"  Error            : {summary['n_error']}")
    print(f"  DINO mean        : {overall.get('dino_mean')}")
    print(f"  CLIP-I mean      : {overall.get('clip_i_mean')}")
    print(f"  LPIPS mean       : {overall.get('lpips_mean')}")
    print(f"  FID overall      : {overall.get('fid')}")
    print(f"  Predictions      → {predictions_path}")
    print(f"  Summary          → {summary_path}")


if __name__ == "__main__":
    main()
