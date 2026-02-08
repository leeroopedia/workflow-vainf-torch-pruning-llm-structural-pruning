"""Execute the pruning step: iterate groups and prune in-place.

Runs the pruner in interactive mode, yielding each dependency group
and pruning it sequentially.
"""

import logging

import torch_pruning as tp

logger = logging.getLogger(__name__)


def execute_pruning(pruner: tp.pruner.BasePruner) -> None:
    """Execute structural pruning on the model in-place.

    Runs the pruner in interactive mode, iterating through all
    dependency groups and pruning each one. Weights are physically
    removed from all coupled layers.

    Args:
        pruner: A configured BasePruner from create_pruner().
    """
    group_count = 0
    for group in pruner.step(interactive=True):
        group.prune()
        group_count += 1

    logger.info("Pruning complete — %d groups processed", group_count)
