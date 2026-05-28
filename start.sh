#!/usr/bin/env bash
# Start the PDF RAG server
set -e

cd "$(dirname "$0")"

echo ""
echo "  ╔══════════════════════════════════════╗"
echo "  ║       PDF RAG — Document Q&A         ║"
echo "  ╚══════════════════════════════════════╝"
echo ""

# Optional: check for Ollama
if command -v ollama &>/dev/null; then
  echo "  ✓ Ollama found — generative answers enabled"
  echo "  → Make sure a model is pulled:"
  echo "      ollama pull llama3   (or mistral / phi3)"
else
  echo "  ⚠  Ollama not found — extractive fallback will be used"
  echo "     Install from https://ollama.ai for generative answers"
fi

echo ""
echo "  Starting server at http://localhost:8000"
echo "  Press Ctrl+C to stop"
echo ""

python3 server.py
