# Dataset Format — RIG-Bench

Download the full dataset from Hugging Face:

```bash
python -m pip install -U huggingface_hub
hf download \
    Abbyyyt/RIG-Bench \
    --repo-type dataset \
    --local-dir data/RIG-Bench
```

After download, `data/RIG-Bench/` contains:

```
data/RIG-Bench/
    samples.jsonl              # 2000 task descriptions (one JSON object per line)
    images/
        <sample_id>/
            input_0.jpg        # context images given to the model (input_0, input_1, ...)
            target.jpg         # ground-truth output image
            demo_<n>_input_0.jpg   # few-shot demo input (present for some subtasks)
            demo_<n>_output_0.jpg  # few-shot demo output
```

---

## samples.jsonl schema

Each line is a JSON object:

| Field | Type | Description |
|---|---|---|
| `sample_id` | `str` | Four-digit identifier, e.g. `"0001"` |
| `main_family` | `str` | One of 4 task families (see below) |
| `subtask` | `str` | One of 11 fine-grained subtasks (see below) |
| `input.images[]` | `list` | Context images; each entry has `path` (dataset-relative) and `order` |
| `input.text` | `str` | Short instruction describing the task. Generation in the paper uses the evaluation prompts in `inference/prompts/` (see `inference/README.md`) |
| `input.examples[]` | `list` | Few-shot demo pairs; each has `input_images` and `output_images` (path lists) |
| `output.target_image` | `str` | Dataset-relative path to the ground-truth image |

**Image paths** are dataset-relative (e.g. `images/0001/input_0.jpg`).
Resolve them against the `data/RIG-Bench/` root.

---

## Task taxonomy

### 4 main families

| Family | Count |
|---|---|
| Transformation-based | 589 |
| Scenario-based | 586 |
| Pattern & Structure | 457 |
| Concept-based | 368 |

### 11 subtasks

| Subtask | Family | Count |
|---|---|---|
| `matrix_reasoning` | Pattern & Structure | 326 |
| `geometric_analogy` | Transformation-based | 240 |
| `attribute_analogy` | Transformation-based | 240 |
| `interaction_concept` | Concept-based | 216 |
| `cross_domain_analogy` | Scenario-based | 180 |
| `scene_temporal_inference` | Scenario-based | 180 |
| `abstract_concept` | Concept-based | 152 |
| `visual_spatial_reasoning` | Pattern & Structure | 131 |
| `style_preference` | Scenario-based | 130 |
| `rule_transfer` | Transformation-based | 109 |
| `scientific_process` | Scenario-based | 96 |

---

## Annotated examples

See `data/demo_samples/` for six example records covering six different subtasks.
