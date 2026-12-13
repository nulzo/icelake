"""Bot guard and consent enforcement (ported from memory_bot_guard, hardened).

Bot accounts are never memory subjects. Opted-out users are never observed or
recalled. ``user_id=None`` (server scope) is always allowed.
"""

from __future__ import annotations

from collections.abc import Iterable

from icelake.governance import blocked_participants, fact_participants
from icelake.models.facts import FactRecord
from icelake.ports.store import MemoryStore


class BotGuard:
    """Tracks bot accounts that must never receive stored memories."""

    def __init__(self) -> None:
        self._bot_ids: set[str] = set()

    def register(self, user_id: str) -> None:
        self._bot_ids.add(str(user_id))

    def register_many(self, user_ids: tuple[str, ...]) -> None:
        self._bot_ids.update(str(uid) for uid in user_ids)

    def note_author(self, author_id: str | None, *, is_bot: bool) -> None:
        if is_bot and author_id:
            self._bot_ids.add(str(author_id))

    def is_bot(self, user_id: str | None) -> bool:
        return user_id is not None and str(user_id) in self._bot_ids

    def exclude(self, user_ids: Iterable[str]) -> tuple[str, ...]:
        """Drop registered bots, preserving order and uniqueness."""
        return tuple(user_id for user_id in dict.fromkeys(user_ids) if not self.is_bot(user_id))


class ConsentPolicy:
    """Opt-out checks against the store."""

    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def is_blocked(self, guild_id: str, user_id: str) -> bool:
        return await self._store.get_opt_out(guild_id, user_id)

    async def blocked_ids(self, guild_id: str, user_ids: tuple[str, ...]) -> frozenset[str]:
        """Resolve current opt-outs in bounded batches without per-user tasks."""
        return await blocked_participants(self._store, guild_id, user_ids)


class SubjectGate:
    """Combined admission check for making a subject out of a user id."""

    def __init__(self, guard: BotGuard, consent: ConsentPolicy) -> None:
        self._guard = guard
        self._consent = consent

    async def allows(self, guild_id: str, user_id: str | None) -> bool:
        if user_id is None:
            return True
        if self._guard.is_bot(user_id):
            return False
        return not await self._consent.is_blocked(guild_id, user_id)

    async def allowed_ids(self, guild_id: str, user_ids: Iterable[str]) -> frozenset[str]:
        """Apply the bot guard locally and query durable consent once per batch."""
        humans = self._guard.exclude(user_ids)
        return frozenset(humans) - await self._consent.blocked_ids(guild_id, humans)

    async def filter_records(
        self, guild_id: str, records: tuple[FactRecord, ...]
    ) -> tuple[FactRecord, ...]:
        """Hide facts involving any participant barred from memory."""
        participants = tuple(fact_participants(record) for record in records)
        allowed = await self.allowed_ids(guild_id, (uid for ids in participants for uid in ids))
        return tuple(
            record
            for record, ids in zip(records, participants, strict=True)
            if allowed.issuperset(ids)
        )

    async def allows_fact(self, record: FactRecord) -> bool:
        """Check every participant governing a fact's visibility."""
        return bool(await self.filter_records(record.guild_id, (record,)))

    def exclude_bots(self, user_ids: Iterable[str]) -> tuple[str, ...]:
        return self._guard.exclude(user_ids)
