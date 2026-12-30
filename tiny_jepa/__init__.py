"""tiny-jepa: a tiny, hackable, action-conditioned JEPA world model.

Pure numpy. Zero required dependencies. Pip-installable, ONNX-exportable.
"""

from .model import TinyJEPA, to_patches, from_patches, one_hot
from .envs import OrbyWorld, SnakeWorld, GymWrapper
from .hjepa import HierarchicalJEPA, train_slow_level
from .planning import cem_plan
from .sadl import (
    SADLRegularizer,
    canonical_capacity,
    effective_rank,
    relative_excitation_capacity,
)

__all__ = [
    "TinyJEPA",
    "HierarchicalJEPA",
    "train_slow_level",
    "cem_plan",
    "SnakeWorld",
    "OrbyWorld",
    "GymWrapper",
    "to_patches",
    "from_patches",
    "one_hot",
    "SADLRegularizer",
    "canonical_capacity",
    "relative_excitation_capacity",
    "effective_rank",
]

__version__ = "0.1.2"
