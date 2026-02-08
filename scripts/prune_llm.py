#!/usr/bin/env python3
"""Structurally prune a large language model and evaluate perplexity.

This is the main entry point for the LLM structural pruning workflow.
It loads a HuggingFace causal LM, discovers its attention/MLP structure,
prunes entire heads and hidden dimensions using magnitude-based importance,
updates the model config, evaluates perplexity on WikiText-2, and
optionally saves the pruned model.

Usage:
    python scripts/prune_llm.py --model meta-llama/Llama-3.1-8B --pruning_ratio 0.5
    python scripts/prune_llm.py --model Qwen/Qwen2.5-7B --pruning_ratio 0.428571428 --max_seq_len 4096
    python scripts/prune_llm.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import load_llm, load_tokenizer
from src.pruning import create_pruner, discover_structure, execute_pruning, update_model_config
from src.evaluation import eval_ppl
from src.utils import save_model, set_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="HuggingFace model identifier (e.g., meta-llama/Llama-3.1-8B)",
    )
    parser.add_argument(
        "--pruning_ratio",
        type=float,
        default=0.5,
        help="Fraction of hidden dimensions / heads to remove (default: 0.5)",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=None,
        help="Optional cap on sequence length to avoid OOM",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility (default: 0)",
    )
    parser.add_argument(
        "--round_to",
        type=int,
        default=4,
        help="Round pruned channel counts to multiples of this value (default: 4)",
    )
    parser.add_argument(
        "--save_model",
        type=str,
        default=None,
        help="Directory to save the pruned model. If not set, model is not saved.",
    )
    parser.add_argument(
        "--skip_eval",
        action="store_true",
        help="Skip perplexity evaluation after pruning",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    # Step 1: Load LLM and tokenizer
    logger.info("Step 1/7: Loading model and tokenizer")
    model = load_llm(args.model, max_seq_len=args.max_seq_len)
    tokenizer = load_tokenizer(args.model)

    device = torch.device("cuda:0")
    if "30b" in args.model or "65b" in args.model:
        device = model.hf_device_map["lm_head"]
    logger.info("Using device: %s", device)

    # Step 2: Discover attention/MLP structure
    logger.info("Step 2/7: Discovering attention/MLP structure")
    structure = discover_structure(model)

    # Prepare example input for dependency tracing
    text = "Hello world."
    inputs = torch.tensor(tokenizer.encode(text)).unsqueeze(0).to(model.device)

    # Step 3: Configure and create pruner
    logger.info("Step 3/7: Creating pruner (ratio=%.4f)", args.pruning_ratio)
    import torch_pruning as tp

    tp.utils.print_tool.before_pruning(model)

    pruner = create_pruner(
        model=model,
        inputs=inputs,
        structure=structure,
        pruning_ratio=args.pruning_ratio,
        round_to=args.round_to,
    )

    # Step 4: Execute pruning
    logger.info("Step 4/7: Executing pruning")
    execute_pruning(pruner)

    # Step 5: Update model configuration
    logger.info("Step 5/7: Updating model configuration")
    update_model_config(model, structure)

    tp.utils.print_tool.after_pruning(model, do_print=True)
    logger.info("Updated config: %s", model.config)

    # Clean up pruner
    del pruner
    torch.cuda.empty_cache()
    model.eval()

    num_params = sum(p.numel() for p in model.parameters())
    logger.info("Parameters after pruning: %d", num_params)

    # Step 6: Evaluate perplexity
    if not args.skip_eval:
        logger.info("Step 6/7: Evaluating perplexity on WikiText-2")
        ppl = eval_ppl(model, tokenizer, device)
        logger.info("WikiText-2 perplexity: %.2f", ppl)
    else:
        logger.info("Step 6/7: Skipping perplexity evaluation")

    # Step 7: Save pruned model
    if args.save_model:
        logger.info("Step 7/7: Saving pruned model to %s", args.save_model)
        save_model(model, tokenizer, args.save_model)
    else:
        logger.info("Step 7/7: No save path specified, skipping save")

    logger.info("Done!")


if __name__ == "__main__":
    main()
