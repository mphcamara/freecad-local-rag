# chore issues

## python version

`pyproject.toml` requires Python `>=3.15`. The ML stack (PyTorch via sentence-transformers, Chroma, LangChain) may not ship packages for 3.15 yet. FreeCAD also usually bundles its own Python, and the deck says to settle this early because Sprint 2 depends on it.

desicion: Python 3.12
pyproject.toml: `requires_python = ">=3.12, <3.13`

## gemma model

The version originally planned was `gemma2:9b` from the LinuxLLMGuidance. On April 26, gemma4 was released; the models are trained to be multilingual. So, we could use a single model for embeddings, LLM, and judging if that would be more efficient. This may be something to look into.

decision: