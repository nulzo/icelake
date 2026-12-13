"""Keep complete observations independently of the bounded citation view.

A question and its reply are one observation. Two repetitions of the same
assertion are alternatives. Legacy citations have no boundaries, so preserve
them together until a fresh observation supplies independent evidence.
"""

from __future__ import annotations

import json
from contextlib import AbstractAsyncContextManager
from datetime import datetime
from hashlib import sha256
from typing import Protocol

from pydantic import Field

from icelake.models.common import FrozenModel
from icelake.models.facts import FactRecord, MemoryTier, SourceRef

DISPLAY_REFS = 8


class Support(FrozenModel):
    """One complete, revision-bound observation of a fact."""

    refs: tuple[SourceRef, ...] = Field(min_length=1)
    observed_at: datetime
    confidence: float = Field(ge=0, le=1)
    occurrences: int = Field(default=1, ge=1)

    @property
    def key(self) -> str:
        # Speaker labels, render order and excerpts may change on replay.
        ids = sorted({(r.guild_id, r.message_id, r.revision) for r in self.refs})
        return sha256(json.dumps(ids).encode()).hexdigest()


def citation_view(groups: tuple[Support, ...]) -> tuple[SourceRef, ...]:
    """Pack whole observations only, always retaining at least one complete set."""
    refs: dict[SourceRef, None] = {}
    for group in groups:
        if refs and len(refs) + len(group.refs) > DISPLAY_REFS:
            break
        refs.update(dict.fromkeys(group.refs))
    return tuple(refs)


class EvidenceStore(Protocol):
    """Shared transaction rules for the three stores. No provider calls inside."""

    def transaction(self) -> AbstractAsyncContextManager[object]: ...
    async def get_fact(self, guild_id: str, fact_id: str) -> FactRecord | None: ...
    async def put_support(self, guild_id: str, fact_id: str, group: Support) -> bool: ...
    async def supports(self, guild_id: str, fact_id: str, *, limit: int) -> tuple[Support, ...]: ...
    async def remove_supports(self, guild_id: str, fact_id: str, message_id: str) -> int: ...

    async def apply_reinforcement(
        self,
        guild_id: str,
        fact_id: str,
        *,
        occurrences_delta: int,
        strength: float,
        last_reinforced_at: datetime,
        expires_at: datetime | None,
        tier: MemoryTier,
        confidence: float,
        citations: tuple[SourceRef, ...] | None = None,
        updated_at: datetime | None = None,
    ) -> FactRecord | None: ...

    async def reinforce_fact(
        self,
        guild_id: str,
        fact_id: str,
        *,
        occurrences_delta: int,
        strength: float,
        last_reinforced_at: datetime,
        expires_at: datetime | None,
        tier: MemoryTier,
        confidence: float,
        extra_citations: tuple[SourceRef, ...] = (),
        observation_confidence: float | None = None,
    ) -> FactRecord | None:
        """Deduplicate observations and update the display view with the fact atomically."""
        if not extra_citations:
            return await self.apply_reinforcement(
                guild_id,
                fact_id,
                occurrences_delta=occurrences_delta,
                strength=strength,
                last_reinforced_at=last_reinforced_at,
                expires_at=expires_at,
                tier=tier,
                confidence=confidence,
            )
        async with self.transaction():
            fact = await self.get_fact(guild_id, fact_id)
            if fact is None or not fact.is_active:
                return None
            group = Support(
                refs=extra_citations,
                observed_at=last_reinforced_at,
                confidence=confidence if observation_confidence is None else observation_confidence,
            )
            if not await add_observation(self, fact, group):
                return fact
            groups = await self.supports(guild_id, fact_id, limit=DISPLAY_REFS)
            return await self.apply_reinforcement(
                guild_id,
                fact_id,
                occurrences_delta=occurrences_delta,
                strength=strength,
                last_reinforced_at=last_reinforced_at,
                expires_at=expires_at,
                tier=tier,
                confidence=confidence,
                citations=citation_view(groups),
            )


def same_context(fact: FactRecord, refs: tuple[SourceRef, ...]) -> bool:
    """Only equivalent sets of contributors and rooms can share a bounded view."""
    return {(r.author_id, r.channel_id) for r in refs} == {
        (r.author_id, r.channel_id) for r in fact.citations
    }


async def add_observation(store: EvidenceStore, fact: FactRecord, group: Support) -> bool:
    """Keep alternatives within one participant and room boundary."""
    if any(ref.guild_id != fact.guild_id or not ref.message_id for ref in group.refs):
        raise ValueError("Invalid source identity")
    if fact.citations:
        # The visible participants govern opt-outs and purge even for off-page sources.
        if not same_context(fact, group.refs):
            return False
        if not await store.supports(fact.guild_id, fact.id, limit=1):
            await store.put_support(
                fact.guild_id,
                fact.id,
                Support(
                    refs=fact.citations,
                    confidence=fact.confidence,
                    occurrences=fact.occurrences,
                    observed_at=fact.last_reinforced_at or fact.created_at or group.observed_at,
                ),
            )
    return await store.put_support(fact.guild_id, fact.id, group)


async def retain_alternative(
    store: EvidenceStore, fact: FactRecord, message_id: str, changed_at: datetime
) -> bool:
    """Remove every group needing this revision, then refill from independent ones."""
    removed = await store.remove_supports(fact.guild_id, fact.id, message_id)
    if not removed:
        return False
    survivors = await store.supports(fact.guild_id, fact.id, limit=DISPLAY_REFS)
    if not survivors:
        return False
    await store.apply_reinforcement(
        fact.guild_id,
        fact.id,
        occurrences_delta=-min(removed, fact.occurrences - 1),
        strength=max(1.0, fact.strength - removed),
        last_reinforced_at=survivors[0].observed_at,
        updated_at=changed_at,
        expires_at=fact.expires_at,
        tier=fact.tier,
        confidence=max(s.confidence for s in survivors),
        citations=citation_view(survivors),
    )
    return True
