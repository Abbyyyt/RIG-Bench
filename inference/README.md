# Generation adapters

`inference/run_model.py` drives every model through a small adapter
(`inference/<adapter>/infer.py`, interface described at the top of
`run_model.py`). This directory contains the adapters for all models evaluated
in the paper, the paper's prompts, and the exact generation settings.

## Prompts

The runner uses the paper's 36 task-specific templates in
[`prompts/templates.json`](prompts/templates.json) and sample descriptions in
[`prompts/sample_prompts.jsonl`](prompts/sample_prompts.jsonl). All adapters
receive the corresponding visual context, demonstrations, and task prompt.

## Models

| Paper name | `--model` | Weights / API | Env (`envs/`) | GPUs used |
|---|---|---|---|---|
| BAGEL | `bagel` | `ByteDance-Seed/BAGEL-7B-MoT` | `bagel.yml` | 1x H200 141GB |
| Emu3.5 | `emu3_5_image_vllm` | `BAAI/Emu3.5-Image`, `BAAI/Emu3.5-VisionTokenizer` | `emu3_5_image_vllm.yml` | 2x H200 141GB |
| FLUX.2 | `flux2_dev` | `black-forest-labs/FLUX.2-dev` (gated) | `flux2.yml` | 2x H200 141GB |
| Qwen-Image | `qwen_image` | `Qwen/Qwen-Image-Edit-2509` | `qwen-image.yml` | 1x H200 141GB |
| Wan2.2-14B | `wan22_i2v` | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | `wan22.yml` | 2x H200 141GB |
| VBVR-Wan2.2-14B | `vbvr_wan22` | `Video-Reason/VBVR-Wan2.2` | `wan22.yml` | 2x H200 141GB |
| GPT Image 1 | `gpt_image_1` | OpenAI API (`OPENAI_API_KEY`) | `pip install openai` | none |
| Gemini 3 Pro Image | `gemini_image` | Gemini API (`GEMINI_API_KEY`) | `pip install google-genai` | none |
| Gemini 3.1 Flash Image | `gemini_image` + `{"model_id": "gemini-3.1-flash-image-preview"}` | Gemini API | `pip install google-genai` | none |

### Setup

From the repository root, create and activate the environment for the model you want to run. Each `envs/*.yml` file lists any post-install steps in its header. For BAGEL:

```bash
conda env create -f envs/bagel.yml
conda activate bagel
```

Complete the BAGEL post-install steps in [`envs/bagel.yml`](../envs/bagel.yml). BAGEL and Emu3.5 also require the official source repositories:

```bash
bash scripts/setup_third_party.sh
```

`envs/pinned/<env>.txt` records the package versions used for the paper runs.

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

`configs/<adapter>.json` holds the `--extra-kwargs` for the open models and GPT Image 1 (seed 42 where applicable). The Gemini adapter uses its defaults for the paper runs. The paper reports one generation per sample.

```bash
M=bagel   # or emu3_5_image_vllm, flux2_dev, qwen_image
python inference/run_model.py --model $M --run-name ${M}_paper \
    --extra-kwargs "$(cat inference/configs/$M.json)"

# Video-model runs:
python inference/run_model.py --model wan22_i2v --run-name wan22_paper \
    --exclude-main-family Concept-based \
    --extra-kwargs "$(cat inference/configs/wan22_i2v.json)"
python inference/run_model.py --model vbvr_wan22 --run-name vbvr_wan22_paper \
    --exclude-main-family Concept-based \
    --extra-kwargs "$(cat inference/configs/vbvr_wan22.json)"

# API models (set OPENAI_API_KEY or GEMINI_API_KEY):
python inference/run_model.py --model gpt_image_1 --run-name gpt_image_1_paper \
    --extra-kwargs "$(cat inference/configs/gpt_image_1.json)"
python inference/run_model.py --model gemini_image --run-name gemini3pro_paper
python inference/run_model.py --model gemini_image --run-name gemini31flash_paper \
    --extra-kwargs '{"model_id": "gemini-3.1-flash-image-preview"}'
```

Add `--shard-id $SLURM_ARRAY_TASK_ID --num-shards N` to split a run over a
job array; `--skip-existing` resumes.

Video adapters save their clips under `outputs/<run>/videos/` and return the
final frame for image evaluation.
