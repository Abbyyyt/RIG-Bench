# Thinking in Pictures: A Systematic Benchmark for Reasoning-driven Image Generation

**[Yutong Liu](https://abbyyyt.github.io/)**<sup>1,2,&#42;</sup> · **[Nan Huang](https://nnanhuang.github.io/)**<sup>1,&#42;</sup> · **[Xu Cao](https://www.irohxucao.com/)**<sup>1,†</sup> · **[James M. Rehg](https://rehg.org/)**<sup>1,†</sup><br>
<sup>1</sup>University of Illinois Urbana-Champaign · <sup>2</sup>New York University<br>
<sup>&#42;</sup>Equal contribution<br>
**NeurIPS 2026 E&D Track**

**A benchmark for reasoning-driven image generation.** Given visual context and an instruction, a model must infer the underlying rule and generate an answer image. A plausible-looking image is not enough: the generated image must satisfy the visual reasoning task.

[Paper (PDF)](https://openreview.net/pdf?id=N0bv4quGJQ) · [Dataset](https://huggingface.co/datasets/Abbyyyt/RIG-Bench)

![Examples from the four RIG-Bench task families](assets/data_overview.png)

## What is in the benchmark?

RIG-Bench contains 2,000 curated samples across four families and 11 subtasks. Each sample has context images, an instruction, optional demonstration pairs, and a target image used for evaluation.

| Family | Samples | Reasoning task |
| --- | ---: | --- |
| Concept-based | 368 | Infer a shared interaction or abstract concept from examples. |
| Transformation-based | 589 | Apply a demonstrated geometric, attribute, or rule transformation. |
| Pattern & Structure | 457 | Complete a matrix or spatial pattern. |
| Scenario-based | 586 | Infer a scientific process, scene progression, analogy, or visual style. |

The model produces one answer image per sample. The evaluation combines DINOv2, CLIP-I, LPIPS, and FID with a subtask-specific LLM judge rubric. The nine models studied in the paper have adapters in [`inference/`](inference/README.md).

## Get the data

Download the full dataset into the location expected by the scripts:

```bash
python -m pip install -U huggingface_hub
hf download Abbyyyt/RIG-Bench \
    --repo-type dataset --local-dir data/RIG-Bench
```

`data/RIG-Bench/samples.jsonl` contains 2,000 records. See [`data/DATA_FORMAT.md`](data/DATA_FORMAT.md) for the schema.

## Run a model

Set up the environment for your chosen model using [`inference/README.md`](inference/README.md), which lists the nine paper models, checkpoints, prompts, and model-specific configurations. For example, in the BAGEL environment:

```bash
python inference/run_model.py --model bagel --run-name bagel_paper \
    --extra-kwargs "$(cat inference/configs/bagel.json)"
```

The runner writes `outputs/<run_name>/metadata.jsonl`, generated images under `outputs/<run_name>/images/`, and a run summary. Use `--skip-existing` to resume a partial generation run. Commands for all nine models are in [`inference/README.md`](inference/README.md).

## Evaluate generated images

Install the evaluation dependencies, then compute reference-based metrics:

```bash
python -m pip install -r requirements.txt
python evaluation/compute_metrics.py --model-run bagel_paper --device cuda:0
```

The script reports DINOv2, CLIP-I, LPIPS, and FID in `evaluation/image_metric_runs/bagel_paper/`.

For rubric-based judging, set `GEMINI_API_KEY` and run:

```bash
python evaluation/llm_judge.py \
    --predictions outputs/bagel_paper/metadata.jsonl \
    --output evaluation/output/bagel_paper/judge_scores.jsonl \
    --n-runs 3 --workers 2 --skip-existing
```

The judge scores visual quality, structural alignment, and reasoning correctness from 0 to 5. Each sample is judged three times and the scores are averaged. The composite is `0.15 × VQ + 0.20 × SA + 0.65 × RC`; the mean across samples is multiplied by 20 for a 0–100 score. Rubrics are in [`evaluation/rubrics.yaml`](evaluation/rubrics.yaml).

## Repository guide

| Path | Contents |
| --- | --- |
| [`data/`](data/) | Dataset format and six example records. |
| [`inference/`](inference/) | Generation runner, prompts, configurations, and model adapters. |
| [`envs/`](envs/) | Model-specific environments and pinned dependencies. |
| [`evaluation/`](evaluation/) | Image metrics, LLM judge, and rubrics. |
| [`scripts/`](scripts/) | Evaluation demo and third-party setup helpers. |

Open-model generations in the paper used NVIDIA H200 GPUs (141 GB HBM3e).

## Citation

If you use RIG-Bench, please cite the paper:

```bibtex
@inproceedings{liu2026thinkinginpictures,
  title     = {Thinking in Pictures: A Systematic Benchmark for Reasoning-driven Image Generation},
  author    = {Yutong Liu and Nan Huang and Xu Cao and James M. Rehg},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=N0bv4quGJQ}
}
```
