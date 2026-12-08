# chore issues

## python version

`pyproject.toml` requires Python `>=3.15`. The ML stack (PyTorch via sentence-transformers, Chroma, LangChain) may not ship packages for 3.15 yet. FreeCAD also usually bundles its own Python, and the deck says to settle this early because Sprint 2 depends on it.

desicion: Python 3.11
pyproject.toml: `requires_python = ">=3.11, <3.12`

## gemma model

The version originally planned was `gemma2:9b` from the LinuxLLMGuidance. On April 26, gemma4 was released; could be a new angle.

### Local Ollama Comparison: Gemma 4 E4B vs. Gemma 2 9B (according to ai)

| Feature | Gemma 4 E4B (`gemma4:e4b`) | Gemma 2 9B (`gemma2:9b`) |
| :--- | :--- | :--- |
| **Ollama Download (4-bit)** | ~6.6 GB (includes vision/audio projectors & draft weights) | ~5.5 GB |
| **Active Compute** | 4.5B effective parameters (8B total with embeddings) | 9.24B dense parameters |
| **Runtime Memory (at 4K–8K ctx)** | ~8 GB (fits 8 GB VRAM tightly; ideal on 12 GB+ GPU or 16 GB+ Mac) | ~7–8 GB (frequently spills into CPU RAM on 8 GB GPUs) |
| **Max Context (`num_ctx`)** | 128K (uses sliding-window attention to keep KV cache light) | 8K |
| **Local Capabilities** | Text, vision, audio, thinking mode, native system prompt & tool calling | Text only (no native system role or multimodal support) |


decision: gemma4:e4b