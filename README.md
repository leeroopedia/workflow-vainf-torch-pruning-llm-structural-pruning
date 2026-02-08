# LLM Structural Pruning with Torch-Pruning

> Structurally prune large language models (Llama, Phi, Qwen, DeepSeek) by removing entire attention heads and hidden dimensions, then evaluate quality with WikiText-2 perplexity.

## Overview

### What is this?

This workflow compresses large language models by physically removing entire attention heads and hidden dimensions from the model architecture. Unlike weight masking or sparsity approaches, structural pruning produces a smaller, dense model that runs faster on standard hardware without requiring sparse computation support.

### Why use this?

Large language models require significant GPU memory and compute for inference. When deploying to constrained environments (edge devices, cost-limited cloud instances), you need a smaller model. Structural pruning reduces the model's width — fewer attention heads, smaller hidden dimensions, narrower MLP layers — yielding a genuinely smaller model that can be loaded and served with standard HuggingFace APIs. Without this workflow, you would need to manually trace complex inter-layer dependencies across attention projections, MLP layers, and normalization layers to ensure consistent dimension changes.

### When to use this?

Use this workflow when you need to deploy an LLM on hardware with limited memory or compute, and you're willing to accept some quality degradation in exchange for a smaller model. The pruned model is saved in standard HuggingFace format and can be fine-tuned afterward to recover quality.

**Example use cases:**

- Compress a 7B parameter Llama model to ~2B parameters for edge deployment
- Create a smaller Qwen variant that fits in a single consumer GPU's memory
- Reduce inference costs by serving a structurally pruned model
- Generate a smaller initialization for further fine-tuning on domain-specific data

---

## Quick Start

### Prerequisites

- Python 3.10+
- CUDA-capable GPU with sufficient VRAM for the target model (16GB+ for 7B models)
- HuggingFace account with access to gated models (for Llama, etc.)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-vainf-torch-pruning-llm-structural-pruning.git
cd workflow-vainf-torch-pruning-llm-structural-pruning
pip install -r requirements.txt
```

### Basic Usage

```bash
# Prune Llama-3.1-8B by 50% and evaluate perplexity
python scripts/prune_llm.py --model meta-llama/Llama-3.1-8B --pruning_ratio 0.5 --max_seq_len 4096

# Prune and save the result
python scripts/prune_llm.py --model meta-llama/Llama-3.1-8B --pruning_ratio 0.5 --max_seq_len 4096 --save_model ./pruned_llama

# Evaluate perplexity of a saved model
python scripts/eval_ppl.py --model ./pruned_llama --max_seq_len 4096
```

---

## Project Structure

```
workflow-vainf-torch-pruning-llm-structural-pruning/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default pruning parameters
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── loader.py             # Load LLMs and tokenizers from HuggingFace
│   ├── pruning/
│   │   ├── __init__.py
│   │   ├── structure.py          # Discover attention/MLP structure
│   │   ├── pruner_factory.py     # Create and configure the pruner
│   │   ├── executor.py           # Run pruning in interactive mode
│   │   └── config_updater.py     # Update model config after pruning
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── perplexity.py         # WikiText-2 perplexity evaluation
│   └── utils/
│       ├── __init__.py
│       └── helpers.py            # Seeding and model saving
└── scripts/
    ├── prune_llm.py              # Main entry point: prune + evaluate
    └── eval_ppl.py               # Standalone perplexity evaluation
```

**Why this structure?**

The workflow has four distinct concerns — model loading, pruning (itself a multi-step process), evaluation, and utilities. Separating these into `src/models/`, `src/pruning/`, `src/evaluation/`, and `src/utils/` makes each step independently testable and reusable. The `scripts/` directory provides clear entry points that orchestrate these components. This follows standard ML project conventions where `src/` holds library code and `scripts/` holds runnable pipelines.

---

## Configuration

The default configuration is in `config/default.yaml`. All parameters can be overridden via CLI arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | HuggingFace model identifier (e.g., `meta-llama/Llama-3.1-8B`) | *required* |
| `--pruning_ratio` | Fraction of hidden dimensions / heads to remove | `0.5` |
| `--max_seq_len` | Cap on sequence length (prevents OOM on long-context models) | Model's max |
| `--round_to` | Round pruned channel counts to multiples of this value | `4` |
| `--seed` | Random seed for reproducibility | `0` |
| `--save_model` | Directory to save the pruned model | `None` |
| `--skip_eval` | Skip perplexity evaluation after pruning | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows 7 steps executed sequentially:

1. **Load LLM and Tokenizer** — Loads the model in float16 with automatic device mapping and configures sequence length.

2. **Discover Attention/MLP Structure** — Iterates through named modules to find Q/K/V projections (separate or fused QKV) and fused gate-up projections. Detects Grouped Query Attention (GQA).

3. **Configure and Create Pruner** — Initializes a `BasePruner` with L2 magnitude importance. Uses `prune_num_heads=True` to remove entire attention heads, preserving rotary position embedding (RoPE) compatibility.

4. **Execute Pruning** — Runs the pruner in interactive mode, processing each dependency group sequentially. Weights are physically removed from all coupled layers.

5. **Update Model Configuration** — Updates `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `intermediate_size`, and per-module attributes to match the pruned dimensions.

6. **Evaluate Perplexity** — Measures WikiText-2 perplexity to quantify quality degradation.

7. **Save Pruned Model** — Saves using HuggingFace `save_pretrained` for standard reloading.

### Supported Models

Tested with:
- `meta-llama/Llama-3.1-8B`
- `meta-llama/Llama-3.2-3B`
- `meta-llama/Meta-Llama-3-8B`
- `meta-llama/Llama-2-7b-hf`
- `Qwen/Qwen2.5-7B-Instruct`
- `Qwen/Qwen2.5-7B`
- `Qwen/Qwen2-7B`
- `microsoft/Phi-3-mini-4k-instruct`
- `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`

Other Llama-based decoder-only models should work as well.

### GQA Pruning Ratio Constraints

For models with Grouped Query Attention (where `num_key_value_heads < num_attention_heads`), the pruning ratio must be a multiple of `num_kv_heads / num_attn_heads` to produce a valid HuggingFace-compatible model. For example:

- **Qwen2.5-7B** (28 heads, 4 KV heads): ratio must be a multiple of 4/28 = 1/7 (e.g., 1/7, 2/7, 3/7)
- **Llama-3.1-8B** (32 heads, 8 KV heads): ratio must be a multiple of 8/32 = 1/4 (e.g., 0.25, 0.5, 0.75)

```bash
# Qwen2.5-7B: prune 3/7 (~43%) to create a ~2B model
python scripts/prune_llm.py --model Qwen/Qwen2.5-7B --pruning_ratio 0.428571428 --max_seq_len 4096

# Llama-3.1-8B: prune 50%
python scripts/prune_llm.py --model meta-llama/Llama-3.1-8B --pruning_ratio 0.5 --max_seq_len 4096
```

### Saving and Reloading

```bash
# Prune and save
python scripts/prune_llm.py --model meta-llama/Llama-3.1-8B --pruning_ratio 0.5 --save_model ./pruned_llama

# Reload with standard HuggingFace APIs
python -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
model = AutoModelForCausalLM.from_pretrained('./pruned_llama')
tokenizer = AutoTokenizer.from_pretrained('./pruned_llama')
print(model.config)
"
```

---

## References

- [Torch-Pruning](https://github.com/VainF/Torch-Pruning) — The underlying structural pruning library
- [DepGraph: Towards Any Structural Pruning](https://arxiv.org/abs/2301.12900) — The dependency graph algorithm used for consistent structural pruning
- [LLM-Pruner](https://arxiv.org/abs/2305.11627) — Gradient-based LLM pruning (complementary approach)
- [LlamaFactory](https://github.com/hiyouga/LLaMA-Factory) — Recommended for fine-tuning pruned models

---

## License

This project is provided for educational and research purposes. The pruning methodology is based on the [Torch-Pruning](https://github.com/VainF/Torch-Pruning) library (MIT License). Model weights are subject to their respective licenses (Llama Community License, Qwen License, etc.).
