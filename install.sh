#!/usr/bin/env bash
# One-time setup after `pip install -r requirements.txt` (run from the repo root, venv active).
#   bash install.sh
set -euo pipefail

MODEL="${MODEL:-qwen3:8b}"              # must match module_A_tooling/config.py LLM_MODELS
CONTEXT="${OLLAMA_CONTEXT_LENGTH:-16384}" # must be >= the largest context_tokens in LLM_MODELS

echo "== Python packages"
python -c "import langgraph, sentence_transformers, bs4, networkx, scipy" \
  || { echo "missing packages: run pip install -r requirements.txt first"; exit 1; }

echo "== Ollama model $MODEL"
command -v ollama >/dev/null || { echo "install Ollama: https://ollama.com/download"; exit 1; }
ollama list | grep -q "^$MODEL" || ollama pull "$MODEL"

echo "== Embedding model (BAAI/bge-m3, ~2.2 GB, cached by Hugging Face)"
python -c "from module_A_tooling.config import EMBEDDING_MODEL, EMBEDDING_REVISION as R; \
from huggingface_hub import snapshot_download as d; d(EMBEDDING_MODEL, revision=R)"

echo "== Folders"
python -c "from module_A_tooling.config import RUNS_DIR; RUNS_DIR.mkdir(parents=True, exist_ok=True); print(RUNS_DIR)"

echo "== Optional tools"
[ -n "${GROQ_API_KEY:-}" ] && echo "GROQ_API_KEY set" || echo "GROQ_API_KEY not set (only needed once roles move to Groq)"
[ -n "${S2_API_KEY:-}" ] && echo "S2_API_KEY set" || echo "S2_API_KEY not set (optional: better Semantic Scholar rate limits)"
command -v latexmk >/dev/null && echo "latexmk found (PDF report)" || echo "latexmk not found: the report will be .tex only"

cat <<EOF

Done. Start Ollama with a context at least as large as config's context_tokens (Ollama silently cuts
longer prompts), flash attention and a q8 KV cache so qwen3:8b fits in 8 GB of VRAM:

  OLLAMA_CONTEXT_LENGTH=$CONTEXT OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve

Then:  python -m module_A_tooling.orchestrator --topic "..." --seed 2309.11495 --max-papers 20
EOF
