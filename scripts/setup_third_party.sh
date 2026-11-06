#!/usr/bin/env bash
# Clone the official model repos that the BAGEL and Emu3.5 adapters import,
# pinned to the commits used for the paper's generation runs.
#
#   inference/bagel/infer.py             -> third_party/BAGEL
#   inference/emu3_5_image_vllm/infer.py -> third_party/Emu3.5
#
# The other adapters only need pip packages (diffusers / openai / google-genai).
#
# Usage:  bash scripts/setup_third_party.sh

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${REPO_ROOT}/third_party"
cd "${REPO_ROOT}/third_party"

clone_at() {   # <dir> <url> <commit>
    local dir="$1" url="$2" commit="$3"
    if [[ ! -d "${dir}/.git" ]]; then
        git clone "${url}" "${dir}"
    fi
    git -C "${dir}" fetch --quiet origin
    git -C "${dir}" checkout --quiet "${commit}"
    echo "${dir}: $(git -C "${dir}" rev-parse HEAD)"
}

clone_at BAGEL  https://github.com/bytedance-seed/BAGEL.git  056b5fd51a88c1eb4547318609e25d40080fcf87
clone_at Emu3.5 https://github.com/baaivision/Emu3.5.git     8fcf1da48f9c5252fe0a0b8dc842e07b6efcd745

echo
echo "Emu3.5 + vLLM additionally needs its vLLM patch, applied once inside the"
echo "emu3_5_image_vllm environment:"
echo "    conda activate emu3_5_image_vllm"
echo "    (cd third_party/Emu3.5 && python src/patch/apply.py)"
