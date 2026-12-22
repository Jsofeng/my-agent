"""Configurable memory relevance ranking."""

from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import UTC, datetime

from ..config import EdithConfig, config


def _parse_time(value: object) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed
    except ValueError:
        return None


def recency_score(
    memory: Mapping[str, object], now: datetime, settings: EdithConfig = config
) -> float:
    field = "occurred_at" if memory.get("layer") == "episodic" else "updated_at"
    timestamp = _parse_time(memory.get(field) or memory.get("created_at"))
    if timestamp is None:
        return 0.0
    age_days = max(0.0, (now - timestamp).total_seconds() / 86400.0)
    return math.exp(-math.log(2.0) * age_days / max(1.0, settings.recency_half_life_days))


def rank_memory(
    memory: Mapping[str, object],
    similarity: float,
    settings: EdithConfig = config,
    now: datetime | None = None,
) -> float:
    """Combine normalized similarity, recency, importance, and use signals."""
    now = now or datetime.now(UTC)
    sim = max(0.0, min(1.0, (float(similarity) + 1.0) / 2.0))
    rec = recency_score(memory, now, settings)
    raw_importance = memory.get("importance")
    importance_value = float(raw_importance) if isinstance(raw_importance, (int, float)) else 0.0
    importance = max(0.0, min(1.0, importance_value))
    raw_count = memory.get("access_count")
    count = max(0, int(raw_count)) if isinstance(raw_count, (int, float)) else 0
    use = min(1.0, math.log1p(count) / math.log1p(100.0))
    return (
        settings.weight_similarity * sim
        + settings.weight_recency * rec
        + settings.weight_importance * importance
        + settings.weight_use * use
    )
