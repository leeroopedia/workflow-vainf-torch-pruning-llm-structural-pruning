"""Pruning components: structure discovery, pruner setup, execution, and config update."""

from src.pruning.structure import discover_structure
from src.pruning.pruner_factory import create_pruner
from src.pruning.executor import execute_pruning
from src.pruning.config_updater import update_model_config

__all__ = [
    "discover_structure",
    "create_pruner",
    "execute_pruning",
    "update_model_config",
]
