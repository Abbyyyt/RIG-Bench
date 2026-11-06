# Thinking in Pictures: A Systematic Benchmark for Reasoning-driven Image Generation

Evaluation code for **RIG-Bench**, a 2,000-sample benchmark for **R**easoning-driven
**I**mage **G**eneration. Each sample provides N context images plus a generation
instruction; the model must infer the latent rule and produce a single target
image. We score generations with both classical similarity metrics
(FID, DINOv2, CLIP-I, LPIPS) and a rubric-based LLM-as-judge protocol.

> **Anonymous repository for double-blind review.** All author / institution
> identifiers have been removed.

---

## Repository layout

```
.
├── data/
│   ├── demo_samples/           6 example records covering 6 of the 11 subtasks
│   └── DATA_FORMAT.md          dataset schema documentation
├── inference/
│   ├── run_model.py            universal generation runner
│   ├── README.md               models, setup, exact paper settings
│   ├── prompts/                the paper's evaluation prompts (templates + per-sample map)
│   ├── configs/                --extra-kwargs of the published runs
│   └── <adapter>/infer.py      bagel, emu3_5_image_vllm, flux2_dev, qwen_image,
│                               wan22_i2v, vbvr_wan22, gpt_image_1, gemini_image, dummy
├── envs/                       conda envs for the open models
├── evaluation/
│   ├── compute_metrics.py      FID + DINOv2 + CLIP-I + LPIPS
│   ├── llm_judge.py            rubric-based LLM judge
│   ├── summarize.py            rebuild summary from partial judge run
│   └── rubrics.yaml            per-subtask rubric definitions
└── scripts/
    ├── run_demo.sh             end-to-end demo (no GPU required)
    └── setup_third_party.sh    pinned BAGEL / Emu3.5 repos used by their adapters
```

---

## Dataset

Download to `data/RIG-Bench/` from Hugging Face:

```bash
huggingface-cli download \
    anonymous-submission-RIG-bench/RIG-Bench \
    --repo-type dataset \
    --local-dir data/RIG-Bench
```

See `data/DATA_FORMAT.md` for the full schema and `data/demo_samples/` for
annotated examples.

Each line of `samples.jsonl` describes one task:

| Field | Description |
|---|---|
| `sample_id` | Four-digit unique id, used as the output filename |
| `input.images[]` | Context images (dataset-relative paths + order) |
| `input.text` | Short instruction describing the task (the paper's evaluation prompts are in `inference/prompts/`) |
| `input.examples[]` | Few-shot demo pairs (may be empty) |
| `output.target_image` | Ground-truth image path (for metrics) |
| `subtask` | One of 11 fine-grained subtasks |
| `main_family` | One of 4 task families |

---

## Pipelines

### 1. Generation

`inference/run_model.py` dispatches to model-specific adapters.
Each adapter implements `MODEL_INFO`, `load(...)`, and `generate(state, inputs)`.
Adapters for all nine models in the paper are included; see
[`inference/README.md`](inference/README.md) for their environments and the
exact commands that reproduce the paper's generations.

```bash
# full run with a paper model and its paper settings:
python inference/run_model.py --model bagel --run-name bagel_paper \
    --extra-kwargs "$(cat inference/configs/bagel.json)"

# resume a partial run:
python inference/run_model.py --model <your_model> --run-name my_run --skip-existing
```

Output:
```
outputs/<run_name>/
    metadata.jsonl      one record per sample
    images/<id>.png     generated image
    summary.json
```

To add a new model, create `inference/<name>/infer.py` exposing:

```python
MODEL_INFO = {"name": "...", "version": "..."}

def load(device_map="auto", **kwargs):
    # Load and return model state (called once).

def generate(state, inputs: dict, sample_id: str = "", **kwargs):
    # inputs["prompt"]      — the task's prompt template (str)
    # inputs["sample_text"] — the sample's task description (str | None)
    # inputs["test_images"] — list[PIL.Image]
    # inputs["examples"]    — list of {"input_images": [...], "output_images": [...]}
    # inputs["contents"]    — all of the above as one ordered list of str and PIL.Image:
    #   [intro_text?, *example_blocks?, separator?, *test_images, prompt, task_description?]
    # Return: (PIL.Image, extra_metadata_dict)
```

### 2. Classical metrics (FID / DINOv2 / CLIP-I / LPIPS)

```bash
python evaluation/compute_metrics.py \
    --model-run <run_name> \
    --device cuda:0
```

Writes results to `evaluation/image_metric_runs/<run_name>/{predictions.jsonl,summary.json}`
(override with `--output-root`).

### 3. LLM-as-judge (rubric-based)

```bash
export GEMINI_API_KEY=<your key>

python evaluation/llm_judge.py \
    --predictions outputs/<run_name>/metadata.jsonl \
    --output      evaluation/output/<run_name>/judge_scores.jsonl \
    --n-runs 3 --workers 2 --skip-existing --verbose
```

Each judge call sees: input context images, the generated image, the
ground-truth image, and the per-subtask rubric in `evaluation/rubrics.yaml`.
The judge returns three dimensions (Visual Quality / Structural Alignment /
Reasoning Correctness, each 0–5), averaged over `--n-runs`.
Composite score: `0.15·VQ + 0.20·SA + 0.65·RC`, reported on 0–100 scale.

If the process dies before writing the summary, rebuild offline:

```bash
python evaluation/summarize.py evaluation/output/<run_name>/judge_scores.jsonl
```

---

## Quick demo

```bash
pip install -r requirements.txt
bash scripts/run_demo.sh
```

---

## Environment

Classical metrics and LLM judge require:

```
pip install torch torchvision transformers lpips "torchmetrics[image]" \
    pillow google-genai pyyaml huggingface_hub
```

See `requirements.txt`. For model-specific generation environments (CUDA,
flash-attn, vLLM), use the per-model conda envs in `envs/` (see
`inference/README.md`).

---

## Hardware notes

Generation runs were performed on a SLURM cluster with H100 80GB nodes.
Classical metrics require a single GPU; the LLM judge is API-bound (CPU only).