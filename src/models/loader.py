"""Load causal language models and tokenizers from HuggingFace.

Handles model loading with float16 precision, automatic device mapping,
and sequence length configuration.
"""

import logging
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer

logger = logging.getLogger(__name__)


def load_llm(model_name: str, max_seq_len: Optional[int] = None) -> PreTrainedModel:
    """Load a causal language model from HuggingFace.

    Args:
        model_name: HuggingFace model identifier (e.g., "meta-llama/Llama-3.1-8B").
        max_seq_len: Optional cap on sequence length. If None, uses the model's
            max_position_embeddings.

    Returns:
        The loaded model with a `seqlen` attribute set, in eval mode on GPU.
    """
    logger.info("Loading model: %s", model_name)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto",
    )

    max_pos = model.config.max_position_embeddings
    if max_seq_len is not None:
        model.seqlen = min(max_seq_len, max_pos)
    else:
        model.seqlen = max_pos

    logger.info(
        "Model loaded — hidden_size=%d, num_layers=%d, seqlen=%d",
        model.config.hidden_size,
        model.config.num_hidden_layers,
        model.seqlen,
    )
    model.eval()
    return model


def load_tokenizer(model_name: str) -> PreTrainedTokenizer:
    """Load the tokenizer corresponding to a HuggingFace model.

    Args:
        model_name: HuggingFace model identifier.

    Returns:
        The loaded tokenizer.
    """
    logger.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    return tokenizer
