"""Helper utilities for reproducibility and model saving."""

import logging
from pathlib import Path

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.

    Args:
        seed: The seed value.
    """
    np.random.seed(seed)
    torch.random.manual_seed(seed)
    logger.debug("Random seed set to %d", seed)


def save_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    save_dir: str,
) -> None:
    """Save the pruned model and tokenizer using HuggingFace save_pretrained.

    The saved model can be reloaded with AutoModelForCausalLM.from_pretrained.

    Args:
        model: The pruned model with updated config.
        tokenizer: The corresponding tokenizer.
        save_dir: Directory path to save into.
    """
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    logger.info("Model and tokenizer saved to %s", save_dir)
