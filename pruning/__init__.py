from .magnitude_pruning import MagnitudePruning, GradualPruning, LotteryTicketHypothesis
from .structured_pruning import L1FilterPruning, NetworkSlimming

__all__ = [
    "MagnitudePruning",
    "GradualPruning",
    "LotteryTicketHypothesis",
    "L1FilterPruning",
    "NetworkSlimming",
]
