"""Signal mapping and cost-aware historical simulation."""

from .signals import probs_to_signals
from .simulator import run_backtest

__all__ = ["probs_to_signals", "run_backtest"]
