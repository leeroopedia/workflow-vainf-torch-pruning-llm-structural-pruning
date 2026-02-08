#!/usr/bin/env python3
"""Evaluate perplexity of a (pruned or unpruned) causal language model.

Standalone evaluation script that loads a HuggingFace model and computes
WikiText-2 perplexity. Use this to benchmark a pruned model saved with
save_pretrained, or to establish a baseline for an unpruned model.

Usage:
    python scripts/eval_ppl.py --model meta-llama/Llama-3.1-8B
    python scripts/eval_ppl.py --model ./pruned_model --max_seq_len 4096
    python scripts/eval_ppl.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import load_llm, load_tokenizer
from src.evaluation import eval_ppl
from src.utils import set_seed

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
        help="HuggingFace model identifier or path to saved model",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=None,
        help="Optional cap on sequence length",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    model = load_llm(args.model, max_seq_len=args.max_seq_len)
    tokenizer = load_tokenizer(args.model)

    device = torch.device("cuda:0")
    if "30b" in args.model or "65b" in args.model:
        device = model.hf_device_map["lm_head"]

    ppl = eval_ppl(model, tokenizer, device)
    logger.info("WikiText-2 perplexity: %.2f", ppl)


if __name__ == "__main__":
    main()
