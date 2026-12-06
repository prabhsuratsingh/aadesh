"""aadesh_sim: symbolic home-robot simulator for the Aadesh command model.

Main entry points::

    from aadesh_sim import execute, score_example, compute_reward, validate_dataset

See README.md and docs/ for the full description.
"""

from .evaluate import aggregate, evaluate, score_example
from .export import build_dpo_pairs, to_sft_row
from .prompt import SYSTEM_PROMPT, format_completion, format_messages, format_prompt, parse_output
from .reward import batch_rewards, compute_reward
from .safety import RULES
from .scenes import sample_scene
from .simulator import ExecutionResult, execute
from .validate import validate_dataset, validate_example
from .world import CONTAINERS, LOCATIONS, OBJECT_CATALOG, Scene

__version__ = "0.5.0"

__all__ = [
    "aggregate", "evaluate", "score_example", "build_dpo_pairs", "to_sft_row",
    "SYSTEM_PROMPT", "format_completion", "format_messages", "format_prompt", "parse_output",
    "batch_rewards", "compute_reward", "RULES", "sample_scene", "ExecutionResult", "execute",
    "validate_dataset", "validate_example", "CONTAINERS", "LOCATIONS", "OBJECT_CATALOG", "Scene",
]
