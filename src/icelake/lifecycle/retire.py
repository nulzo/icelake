"""Keep graph evidence and the fact history in step with automatic retirement."""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from enum import StrEnum

from icelake.models.facts import FactHistoryEntry, FactHistoryKind, FactRecord
from icelake.ports.store import MemoryStore


class Retirement(StrEnum):
    EXPIRED = "expired"
    PRUNED = "capacity"
    FORGOTTEN = "retention_floor"


async def retire(
    store: MemoryStore, records: Iterable[FactRecord], now: datetime, reason: Retirement
) -> int:
    """Retire selected records inside the maintenance transaction."""
    count = 0
    for fact in records:
        current = await store.transition_fact(
            fact.guild_id, fact.id, valid_until=now, updated_at=now
        )
        if current is None:
            continue
        await store.drop_evidence_from_edges(fact.guild_id, fact.id, now)
        await store.append_history(
            fact.guild_id,
            fact.id,
            FactHistoryEntry(
                at=now,
                kind=FactHistoryKind.INVALIDATED,
                detail=reason.value,
                fact_version=current.version,
            ),
        )
        count += 1
    return count
