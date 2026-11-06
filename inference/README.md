# Generation adapters

`inference/run_model.py` drives every model through a small adapter
(`inference/<adapter>/infer.py`, interface described at the top of
`run_model.py`). This directory contains the adapters for all models evaluated
in the paper, the paper's prompts, and the exact generation settings.

## Prompts

The model never sees the short `input.text` of `samples.jsonl`. It sees the
evaluation prompt used in the paper:

* `prompts/templates.json`: 36 prompt templates, one per source task (`prompt_id`);
* `prompts/sample_prompts.jsonl`: for each `sample_id`, its `prompt_id` and its
  original task description (`sample_text`, `null` for 806 samples).

`run_model.py` gives each adapter the template, the task description, the test
images and the demonstration pairs. Every adapter keeps the same order:
demonstration pairs, then test images, then the template, then the task
description. The open-model adapters put the text into a single string:
`"<template>\n\nTask description:\n<sample_text>"` (the video adapters leave
out the `Task description:` label). The Gemini adapter instead sends an
interleaved list (`inputs["contents"]`). `metadata.jsonl` records `prompt_id`,
`prompt` and `sample_text`, and `evaluation/llm_judge.py` passes them on to
the judge.

## Models

| Paper name | `--model` | Weights / API | Env (`envs/`) | GPUs used |
|---|---|---|---|---|
| BAGEL | `bagel` | `ByteDance-Seed/BAGEL-7B-MoT` | `bagel.yml` | 1x H100 80GB |
| Emu3.5 | `emu3_5_image_vllm` | `BAAI/Emu3.5-Image`, `BAAI/Emu3.5-VisionTokenizer` | `emu3_5_image_vllm.yml` | 2x H100 80GB |
| FLUX.2 | `flux2_dev` | `black-forest-labs/FLUX.2-dev` (gated) | `flux2.yml` | 2x H100 80GB |
| Qwen-Image | `qwen_image` | `Qwen/Qwen-Image-Edit-2509` | `qwen-image.yml` | 1x H100 80GB |
| Wan2.2-14B | `wan22_i2v` | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | `wan22.yml` | 2x H100 80GB |
| VBVR-Wan2.2-14B | `vbvr_wan22` | `Video-Reason/VBVR-Wan2.2` | `wan22.yml` | 2x H100 80GB |
| GPT Image 1 | `gpt_image_1` | OpenAI API (`OPENAI_API_KEY`) | `pip install openai` | none |
| Gemini 3 Pro Image | `gemini_image` | Gemini API (`GEMINI_API_KEY`) | `pip install google-genai` | none |
| Gemini 3.1 Flash Image | `gemini_image` + `{"model_id": "gemini-3.1-flash-image-preview"}` | Gemini API | `pip install google-genai` | none |

`dummy` returns a stamped placeholder image and is meant for testing the
pipeline without a GPU.

### Setup

```bash
# one conda env per model family; each .yml lists its manual post-install steps
conda env create -f envs/bagel.yml

# BAGEL and Emu3.5 import their official repos (pinned commits)
bash scripts/setup_third_party.sh
```

`envs/pinned/<env>.txt` lists the exact package versions of each environment
used for the paper runs (`pip install -r envs/pinned/<env>.txt`).

Weights are fetched from the Hugging Face Hub (`HF_HOME` controls the cache).
`BAGEL_MODEL_PATH` / `WAN22_MODEL_PATH` point the BAGEL / Wan adapters at a
local snapshot instead. FLUX.2-dev is gated: accept its license on the Hub first.
The paper used these revisions (`hf download <repo> --revision <sha>`):

| Repo | Revision |
|---|---|
| `ByteDance-Seed/BAGEL-7B-MoT` | `5019f57d168e5816e8f3f701b17cc816bb7cf24b` |
| `BAAI/Emu3.5-Image` | `b94be7d41ff2b9c971e4e0dd43bcbb5b21c28e6b` |
| `BAAI/Emu3.5-VisionTokenizer` | `a5c45bdb8084763048e094ae124778bfeca7d5ee` |
| `black-forest-labs/FLUX.2-dev` | `26afe3a78bb242c0a8bb181dcc8937bb16e5c66c` |
| `Qwen/Qwen-Image-Edit-2509` | `d3968ef930e841f4c73640fb8afa3b306a78167e` |
| `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | `596658fd9ca6b7b71d5057529bbf319ecbc61d74` |
| `Video-Reason/VBVR-Wan2.2` | `d98d411fd98e864f47101390c620fd4bf5c35f05` |

## Reproducing the paper's runs

`configs/<adapter>.json` holds the exact `--extra-kwargs` of the published
runs (seed 42). Repeated runs only change `seed` (43, 44).

```bash
M=bagel   # any adapter from the table
python inference/run_model.py --model $M --run-name ${M}_paper \
    --extra-kwargs "$(cat inference/configs/$M.json)"

# The two video models take one start frame and skip the 368 Concept-based
# samples (multi-image Bongard sets), i.e. 1,632 samples:
python inference/run_model.py --model wan22_i2v --run-name wan22_paper \
    --exclude-main-family Concept-based \
    --extra-kwargs "$(cat inference/configs/wan22_i2v.json)"

# Gemini (adapter defaults are the paper settings):
python inference/run_model.py --model gemini_image --run-name gemini3pro_paper
python inference/run_model.py --model gemini_image --run-name gemini31flash_paper \
    --extra-kwargs '{"model_id": "gemini-3.1-flash-image-preview"}'
```

Add `--shard-id $SLURM_ARRAY_TASK_ID --num-shards N` to split a run over a
job array; `--skip-existing` resumes.

### Settings that matter

* **At most 3 input images** (`max_input_images: 3`) for BAGEL, Emu3.5,
  FLUX.2 and GPT Image 1. Qwen-Image-Edit-2509 has the same cap by default.
  The adapter keeps the last three images of the ordered list, so the test
  inputs always survive and older demonstration images are dropped first.
  The Gemini models receive every image.
* **Video models** generate a 9-frame 480x832 clip from the first test image
  and are scored on its last frame; the full clip is saved to
  `outputs/<run>/videos/`.
* **Emu3.5** uses `max_new_tokens: 5120` as in the paper. A few large inputs
  make the model pick an image grid that needs more tokens than that. Those
  samples then have no image and are recorded as errors (14 of 2,000 in the
  paper run).
