"""Update model configuration attributes after structural pruning.

After pruning physically removes weights, the model's config and per-module
attributes must be updated to reflect the new dimensions. This is critical
for correct inference and for saving with HuggingFace's save_pretrained.
"""

import logging

import torch.nn as nn

from src.pruning.structure import ModelStructure

logger = logging.getLogger(__name__)


def update_model_config(model: nn.Module, structure: ModelStructure) -> None:
    """Update all model config and module attributes after pruning.

    Updates hidden_size, num_attention_heads, num_key_value_heads,
    intermediate_size, and per-module attributes on each self-attention
    and MLP module.

    Args:
        model: The pruned causal language model.
        structure: The ModelStructure from discover_structure().
    """
    model.config.hidden_size = model.lm_head.in_features

    for name, m in model.named_modules():
        if name.endswith("self_attn"):
            if structure.separate_qkv:
                m.hidden_size = m.q_proj.out_features
            else:
                m.hidden_size = m.qkv_proj.out_features // 3

            m.num_heads = m.hidden_size // m.head_dim
            model.config.num_attention_heads = m.num_heads

            if not structure.is_gqa:
                m.num_key_value_heads = m.num_heads
                model.config.num_key_value_heads = m.num_heads

            if hasattr(m, "num_key_value_groups"):
                m.num_key_value_groups = m.num_heads // model.config.num_key_value_heads

        elif name.endswith("mlp"):
            if hasattr(m, "gate_proj"):
                m.hidden_size = m.gate_proj.in_features
                model.config.intermediate_size = m.gate_proj.out_features
            elif hasattr(m, "gate_up_proj"):
                m.hidden_size = m.gate_up_proj.in_features
                model.config.intermediate_size = m.gate_up_proj.out_features // 2
            else:
                raise ValueError(f"Unknown MLP structure in module: {name}")

    if not structure.is_gqa:
        model.config.num_key_value_heads = model.config.num_attention_heads

    logger.info(
        "Config updated — hidden_size=%d, num_attention_heads=%d, "
        "num_key_value_heads=%d, intermediate_size=%d",
        model.config.hidden_size,
        model.config.num_attention_heads,
        model.config.num_key_value_heads,
        model.config.intermediate_size,
    )
