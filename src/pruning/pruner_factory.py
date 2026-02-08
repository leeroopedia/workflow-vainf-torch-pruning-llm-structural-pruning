"""Create and configure a Torch-Pruning BasePruner for LLM structural pruning.

Sets up magnitude-based importance, head pruning mode, and the dependency
graph needed for consistent structural pruning.
"""

import logging

import torch
import torch.nn as nn
import torch_pruning as tp

from src.pruning.structure import ModelStructure

logger = logging.getLogger(__name__)


def create_pruner(
    model: nn.Module,
    inputs: torch.Tensor,
    structure: ModelStructure,
    pruning_ratio: float = 0.5,
    round_to: int = 4,
) -> tp.pruner.BasePruner:
    """Create a BasePruner configured for LLM structural pruning.

    Uses L2 magnitude-based group importance. Prunes entire attention
    heads (prune_num_heads=True) rather than head dimensions to
    preserve RoPE compatibility.

    Args:
        model: The causal language model to prune.
        inputs: Tokenized example input tensor for dependency tracing.
        structure: Discovered model structure from discover_structure().
        pruning_ratio: Fraction of hidden dimensions / heads to remove.
            For GQA models (e.g., Qwen2.5-7B with 28 heads and 4 KV heads),
            the ratio must be a multiple of num_kv_heads / num_attn_heads.
        round_to: Round pruned channel counts to multiples of this value.

    Returns:
        A configured BasePruner instance ready for execution.
    """
    importance = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="mean")

    pruner = tp.pruner.BasePruner(
        model,
        example_inputs=inputs,
        importance=importance,
        global_pruning=False,
        output_transform=lambda x: x.logits,
        pruning_ratio=pruning_ratio,
        ignored_layers=[model.lm_head],
        num_heads=structure.num_heads,
        prune_num_heads=True,
        prune_head_dims=False,
        head_pruning_ratio=pruning_ratio,
        out_channel_groups=structure.out_channel_groups,
        round_to=round_to,
    )

    logger.info(
        "Pruner created — pruning_ratio=%.4f, round_to=%d, "
        "prune_num_heads=True, prune_head_dims=False",
        pruning_ratio,
        round_to,
    )
    return pruner
