"""Keep the focal speaker, reply context and evidence local to each assertion."""

from __future__ import annotations

import re
from dataclasses import dataclass

from icelake.api.sources import SourceRevision, source_key
from icelake.ingest.roster import Roster
from icelake.models.facts import SourceRef, SourceRole
from icelake.models.operations import ProposedFact
from icelake.ports.queue import IngestQueue, StoredMessage
from icelake.ports.store import MemoryStore

_CONTEXT_CHARS = (800, 300, 200)  # nearest first, at most 1,300 characters per focal turn
_MENTION = re.compile(r"<@!?(\d+)>")


async def _direct_parents(
    messages: tuple[StoredMessage, ...], store: MemoryStore, queue: IngestQueue
) -> dict[str, StoredMessage]:
    """Load at most one retained same-conversation parent per focal message."""
    guild_id = messages[0].guild_id
    ids = dict.fromkeys(m.reply_to_message_id for m in messages if m.reply_to_message_id)
    observations: list[str] = []
    for source_id in ids:
        raw = await store.get_cursor(guild_id, source_key(source_id))
        state = SourceRevision.model_validate_json(raw) if raw else None
        if not state:
            observations.append(source_id)
        elif not state.deleted:
            observations.append(f"{source_id}@{state.revision}")
    if not observations:
        return {}
    rows = await queue.messages_by_ids(guild_id, tuple(observations))
    parents = {row.source_message_id or row.message_id: row for row in rows}
    return {
        m.message_id: parent
        for m in messages
        if m.reply_to_message_id
        and (parent := parents.get(m.reply_to_message_id)) is not None
        and parent.channel_id == m.channel_id
        and parent.thread_parent_id == m.thread_parent_id
        and not parent.author_is_bot
        and parent.message_id != m.message_id
        and parent.created_at <= (m.source_created_at or m.created_at)
    }


type Chains = dict[str, tuple[StoredMessage, ...]]


async def reply_chains(
    messages: tuple[StoredMessage, ...], store: MemoryStore, queue: IngestQueue
) -> Chains:
    """Walk explicit replies in batches. Never infer context from nearby conversation."""
    frontier = messages
    parents: dict[str, StoredMessage] = {}
    for _ in _CONTEXT_CHARS:
        layer = await _direct_parents(frontier, store, queue)
        parents.update(layer)
        frontier = tuple(
            {
                m.message_id: m
                for m in layer.values()
                if m.reply_to_message_id and m.message_id not in parents
            }.values()
        )
        if not frontier:
            break

    chains: Chains = {}
    for message in messages:
        seen = {message.message_id}
        chain: list[StoredMessage] = []
        current = message
        for _ in _CONTEXT_CHARS:
            parent = parents.get(current.message_id)
            if parent is None or parent.message_id in seen:
                break
            chain.append(parent)
            seen.add(parent.message_id)
            current = parent
        if chain:
            chains[message.message_id] = tuple(chain)
    return chains


def _source(message: StoredMessage) -> SourceRef:
    return SourceRef(
        message_id=message.source_message_id or message.message_id,
        observation_id=message.message_id,
        revision=message.source_revision,
        channel_id=message.channel_id,
        guild_id=message.guild_id,
        author_id=message.author_id,
        author_name=message.author_display_name or message.author_username,
        content_snippet=message.content[:4000],
        created_at=message.source_created_at or message.created_at,
    )


def _render(message: StoredMessage, roster: Roster) -> str:
    return _MENTION.sub(
        lambda match: (
            (roster.token_for(match[1]) if match[1] in message.mention_ids else None)
            or "[participant]"
        ),
        re.sub(r"\bp\d+\b", "[literal]", message.content),
    ).replace("\n", " ")


@dataclass(frozen=True, slots=True)
class Dialogue:
    """Only focal turns own receipts. Parents are dependent evidence, never new work."""

    messages: tuple[StoredMessage, ...]
    parents: Chains

    def render(self, roster: Roster) -> tuple[tuple[str, str], ...]:
        """Keep the reply's index stable regardless of available context."""
        rows = []
        for message in self.messages:
            content = _render(message, roster)
            chain = self.parents.get(message.message_id, ())
            for depth in reversed(range(len(chain))):
                parent = chain[depth]
                token = roster.token_for(parent.author_id)
                excerpt = _render(parent, roster)[: _CONTEXT_CHARS[depth]]
                content = f'{content} [reply context only, {token}: "{excerpt}"]'
            rows.append((roster.token_for(message.author_id) or "unknown", content))
        return tuple(rows)

    @property
    def sources(self) -> tuple[SourceRef, ...]:
        return tuple(map(_source, self.messages))

    @property
    def context(self) -> tuple[StoredMessage, ...]:
        return tuple({m.message_id: m for chain in self.parents.values() for m in chain}.values())

    def citations(self, proposal: ProposedFact) -> tuple[SourceRef, ...]:
        indexed = [self.messages[i - 1] for i in dict.fromkeys(proposal.source_message_indexes)]
        supporting = {
            parent.message_id: parent
            for m in indexed
            for parent in reversed(self.parents.get(m.message_id, ()))
        }
        supporting.update({m.message_id: m for m in indexed[:-1]})
        primary = indexed[-1]
        supporting.pop(primary.message_id, None)
        return (
            *map(_source, supporting.values()),
            _source(primary).model_copy(
                update={
                    "role": SourceRole.PRIMARY,
                    "reply_to_message_id": primary.reply_to_message_id
                    if self.parents.get(primary.message_id)
                    else None,
                }
            ),
        )

    def mentions(self, proposal: ProposedFact) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                uid
                for i in proposal.source_message_indexes
                for uid in self.messages[i - 1].mention_ids
            )
        )

    def grounded(self, proposal: ProposedFact, roster: Roster) -> bool:
        """A roster member mentioned elsewhere cannot become an endpoint here."""
        participants = set(self.mentions(proposal))
        for index in proposal.source_message_indexes:
            message = self.messages[index - 1]
            participants.add(message.author_id)
            participants.update(p.author_id for p in self.parents.get(message.message_id, ()))
        tokens = [proposal.subject_token, *re.findall(r"\bp\d+\b", proposal.text)]
        for relation in proposal.relations:
            tokens.extend(t for t in (relation.from_token, relation.to_token) if t)
        return all(t == "server" or roster.user_id_for(t) in participants for t in tokens)
