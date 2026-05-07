"""
Rebuild judge_scores_summary.json from an existing judge_scores.jsonl.

Use when judge.py's main loop completed but the process died before writing
the summary (e.g. ssh disconnect, Ctrl-C, OOM kill).

Usage:
    python evaluation/summarize.py evaluation/output/<run_name>/judge_scores.jsonl
    # writes:  evaluation/output/<run_name>/judge_scores_summary.json

    # batch:
    python evaluation/summarize.py evaluation/output/*/judge_scores.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

WEIGHTS = {"visual_quality": 0.15, "structural_alignment": 0.20, "reasoning_correctness": 0.65}
DIMENSIONS = list(WEIGHTS.keys())


def summarize(records: list[dict]) -> dict:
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


def aggregate_one(jsonl_path: Path) -> Path:
    by_subtask: dict[str, list[dict]] = {}
    by_family: dict[str, list[dict]] = {}
    all_records: list[dict] = []
    n_failed = 0
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("n_runs_ok", 0) == 0:
                n_failed += 1
                continue
            all_records.append(obj)
            by_subtask.setdefault(obj.get("subtask", "unknown"), []).append(obj)
            by_family.setdefault(obj.get("family", "unknown"), []).append(obj)

    summary = {
        "predictions": "<rebuilt from jsonl>",
        "judge_scores": str(jsonl_path),
        "judge_model": "<unknown — rebuilt offline>",
        "judge_provider": "<unknown — rebuilt offline>",
        "n_runs_per_sample": "<unknown — rebuilt offline>",
        "n_samples_scored": len(all_records),
        "n_samples_failed": n_failed,
        "weights": WEIGHTS,
        "overall": summarize(all_records),
        "by_subtask": {k: summarize(v) for k, v in sorted(by_subtask.items())},
        "by_family": {k: summarize(v) for k, v in sorted(by_family.items())},
    }

    out_path = jsonl_path.with_name(jsonl_path.stem + "_summary.json")
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    overall = summary["overall"]
    print(f"\n══ {jsonl_path}")
    print(f"  n_scored={summary['n_samples_scored']}  n_failed={summary['n_samples_failed']}")
    if overall.get("n", 0) > 0:
        print(f"  OVERALL  score_0_100={overall['score_0_100']:.1f} ± {overall['score_0_100_std']:.1f}")
        print(f"  Per-subtask:")
        for st, s in summary["by_subtask"].items():
            print(f"    {st:35s}  n={s['n']:4d}  mean={s['score_0_100']:5.1f}  std={s['score_0_100_std']:5.1f}")
    print(f"  → {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Rebuild judge_scores_summary.json from jsonl(s).")
    ap.add_argument("jsonls", nargs="+", type=Path,
                    help="One or more judge_scores.jsonl paths.")
    args = ap.parse_args()
    for p in args.jsonls:
        if not p.exists():
            print(f"[skip] not found: {p}", file=sys.stderr)
            continue
        aggregate_one(p)


if __name__ == "__main__":
    main()
