"""
Cost tracker
------------
Calculates dollar cost per request from Anthropic token counts
and maintains a rolling total for dashboarding.

Claude Haiku pricing (input: $0.25/1M tokens, output: $1.25/1M tokens)
Claude Sonnet pricing (input: $3.00/1M tokens, output: $15.00/1M tokens)
"""
from collections import deque

from loguru import logger

# Pricing per 1K tokens (USD)
_PRICING = {
    "claude-haiku-4-5-20251001":    {"input": 0.00025, "output": 0.00125},
    "claude-3-haiku-20240307":      {"input": 0.00025, "output": 0.00125},
    "claude-3-5-sonnet-20241022":   {"input": 0.003,   "output": 0.015},
    "claude-sonnet-4-5":            {"input": 0.003,   "output": 0.015},
}
_DEFAULT_PRICING = {"input": 0.00025, "output": 0.00125}

_cost_history: deque = deque(maxlen=500)
_total_spent: float = 0.0


def calculate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Return the dollar cost for one API call."""
    pricing = _PRICING.get(model, _DEFAULT_PRICING)
    cost = (
        (input_tokens  / 1000) * pricing["input"] +
        (output_tokens / 1000) * pricing["output"]
    )
    return round(cost, 6)


def record_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Calculate, record, and return the cost for one API call."""
    global _total_spent
    cost = calculate_cost(model, input_tokens, output_tokens)
    _cost_history.append(cost)
    _total_spent += cost
    logger.debug(
        f"[cost] model={model} input={input_tokens} output={output_tokens} "
        f"cost=${cost:.6f} total=${_total_spent:.4f}"
    )
    return cost


def get_cost_stats() -> dict:
    """Return rolling cost statistics."""
    if not _cost_history:
        return {"requests": 0, "avg_cost_usd": 0, "total_usd": 0}
    data = list(_cost_history)
    return {
        "requests": len(data),
        "avg_cost_usd": round(sum(data) / len(data), 6),
        "min_cost_usd": round(min(data), 6),
        "max_cost_usd": round(max(data), 6),
        "total_usd": round(_total_spent, 4),
    }
