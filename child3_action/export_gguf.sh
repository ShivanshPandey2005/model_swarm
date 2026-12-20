#!/usr/bin/env bash
# Fuse the Child 3 LoRA adapter into SmolLM2-135M-Instruct for Ollama / llama.cpp (the Linux / Docker /
# Jetson path; MLX itself only runs on Apple Silicon).
#
# The adapter is fused into the BF16 base it was trained on and saved as Hugging Face safetensors
# (models/child3/<version>/fused_hf, ~260 MB, git-ignored). `ollama create` converts that folder to GGUF
# itself, using the Modelfile copied next to it. (mlx-lm's own `--export-gguf` writes a tokenizer
# token_type field that current llama.cpp refuses to load, so it is not used.)
set -euo pipefail
VERSION="${CHILD3_VERSION:-child3-smollm2-135m-lora-v2}"
OUT="models/child3/${VERSION}"
PY="${PYTHON:-.venv/bin/python}"

rm -rf "${OUT}/fused_hf"
"$PY" -m mlx_lm fuse \
  --model mlx-community/SmolLM2-135M-Instruct \
  --adapter-path "${OUT}/adapters" \
  --save-path "${OUT}/fused_hf"
cp child3_action/Modelfile "${OUT}/Modelfile"
rm -f "${OUT}/child3.gguf"
du -sh "${OUT}/fused_hf"
echo "Next: (cd ${OUT} && ollama create child3 -f Modelfile)   # or the Compose 'llm' profile does this"
