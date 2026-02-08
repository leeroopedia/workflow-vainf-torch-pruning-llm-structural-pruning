"""Discover the attention and MLP structure of an LLM for pruning.

Iterates through named modules to build head-count and channel-group
dictionaries required by the Torch-Pruning BasePruner.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


@dataclass
class ModelStructure:
    """Holds the discovered attention/MLP structure of an LLM."""

    num_heads: Dict[nn.Module, int] = field(default_factory=dict)
    out_channel_groups: Dict[nn.Module, int] = field(default_factory=dict)
    separate_qkv: bool = True
    is_gqa: bool = False


def discover_structure(model: nn.Module) -> ModelStructure:
    """Discover the attention and MLP structure of a causal LLM.

    Iterates through named modules to find Q/K/V projections and MLP
    gate-up projections. Builds dictionaries mapping layers to head
    counts and channel groups.

    Args:
        model: A HuggingFace causal language model.

    Returns:
        A ModelStructure containing head mappings, channel groups,
        and flags for separate QKV and GQA.
    """
    structure = ModelStructure()
    config = model.config

    for name, m in model.named_modules():
        if name.endswith("self_attn"):
            if hasattr(m, "q_proj"):
                structure.separate_qkv = True
                structure.num_heads[m.q_proj] = config.num_attention_heads
                structure.num_heads[m.k_proj] = config.num_key_value_heads
                structure.num_heads[m.v_proj] = config.num_key_value_heads
            elif hasattr(m, "qkv_proj"):
                structure.separate_qkv = False
                structure.num_heads[m.qkv_proj] = config.num_attention_heads

        if name.endswith("mlp"):
            if hasattr(m, "gate_up_proj"):
                structure.out_channel_groups[m.gate_up_proj] = 2

    structure.is_gqa = config.num_attention_heads != config.num_key_value_heads

    logger.info(
        "Structure discovered — separate_qkv=%s, is_gqa=%s, "
        "num_head_mappings=%d, channel_group_mappings=%d",
        structure.separate_qkv,
        structure.is_gqa,
        len(structure.num_heads),
        len(structure.out_channel_groups),
    )
    return structure
