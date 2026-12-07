"""Simulated live-like order execution and profit maximization (paper trading only)."""

from .paper_broker import PaperBroker, simulate_orders
from .profit_optimizer import ProfitConfig, search_max_profit

__all__ = ["PaperBroker", "simulate_orders", "ProfitConfig", "search_max_profit"]
