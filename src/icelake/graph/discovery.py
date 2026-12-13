"""Indexed member ↔ topic discovery, independent of the top-neighbor UI."""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from itertools import batched

from icelake.errors import StorageUnavailableError
from icelake.graph.collapse import twin_refs
from icelake.graph.episodes import Firsthand
from icelake.graph.topics import TopicCatalog, TopicIntent
from icelake.models.graph import NodeType, RelationEdge
from icelake.ports.store import MemoryStore, NodeRef

type Edges = tuple[RelationEdge, ...]
type Verify = Callable[[Edges], Awaitable[Edges]]

_PAGE = 128


@dataclass(slots=True)
class TopicReader:
    """Per-request scan budget. A truncated search cannot establish absence."""

    store: MemoryStore
    guild_id: str
    linked: dict[str, str]
    catalog: TopicCatalog
    verify: Verify
    firsthand: Firsthand | None = None
    remaining: int = 20_000

    async def _pages(self, anchor: NodeRef, *, incoming: bool) -> AsyncIterator[Edges]:
        after = None
        while True:
            rows = await self.store.topic_page(
                self.guild_id, anchor, incoming=incoming, after=after, limit=_PAGE
            )
            self.remaining -= len(rows)
            if self.remaining < 0:
                raise StorageUnavailableError("Topic search incomplete: narrow the request")
            if not rows:
                return
            yield rows
            if len(rows) < _PAGE:
                return
            last = rows[-1]
            endpoint = (last.src_type, last.src_id) if incoming else (last.dst_type, last.dst_id)
            after = (*endpoint, last.verb)

    def _canonical(self, edge: RelationEdge) -> RelationEdge:
        slug = self.catalog.canonical(edge.dst_id)
        return edge if slug == edge.dst_id else edge.model_copy(update={"dst_id": slug})

    async def members(self, slug: str, intent: TopicIntent, limit: int) -> Edges:
        """Rank eligible people, keeping the matching actions for each returned member."""
        by_member: dict[str, list[RelationEdge]] = {}
        for variant in self.catalog.variants(slug):
            if variant in self.linked:
                continue
            async for page in self._pages((NodeType.ENTITY, variant), incoming=True):
                candidates = tuple(e for e in page if intent.accepts(e.verb))
                if not candidates:
                    continue
                for edge in await self.verify(candidates):
                    if edge.src_type is NodeType.USER and edge.dst_type is NodeType.ENTITY:
                        by_member.setdefault(edge.src_id, []).append(self._canonical(edge))
        if self.firsthand:
            by_member = {
                uid: matches
                for uid, edges in by_member.items()
                if (matches := self.firsthand.select(edges, intent))
            }
        ranked = sorted(by_member, key=lambda uid: (-max(e.weight for e in by_member[uid]), uid))
        return tuple(e for uid in ranked[:limit] for e in by_member[uid])

    async def shared(
        self, members: tuple[str, ...], limit: int, intent: TopicIntent
    ) -> tuple[Edges, ...]:
        """Intersect first, then verify evidence only for plausible matches."""
        common: set[str] | None = None
        groups: list[list[RelationEdge]] = []
        empty: tuple[Edges, ...] = tuple(() for _ in members)
        for uid in members:
            candidates: list[RelationEdge] = []
            for ref in twin_refs(uid, self.linked):
                async for page in self._pages(ref, incoming=False):
                    candidates.extend(
                        e
                        for e in page
                        if intent.accepts(e.verb)
                        and e.dst_id not in self.linked
                        and (common is None or self.catalog.canonical(e.dst_id) in common)
                    )
            common = {self.catalog.canonical(e.dst_id) for e in candidates}
            if not common:
                return empty
            groups.append(candidates)
        verified: list[list[RelationEdge]] = []
        for uid, edges in zip(members, groups, strict=True):
            matches: list[RelationEdge] = []
            for batch in batched(
                (e for e in edges if self.catalog.canonical(e.dst_id) in (common or set())), _PAGE
            ):
                matches.extend(
                    self._canonical(e)
                    for e in await self.verify(batch)
                    if e.src_type is NodeType.USER
                    and e.src_id == uid
                    and e.dst_type is NodeType.ENTITY
                )
            if self.firsthand:
                matches = self.firsthand.select(matches, intent)
            common = {e.dst_id for e in matches}
            if not common:
                return empty
            verified.append(matches)
        return _rank(verified, common or set(), limit)


def _rank(groups: list[list[RelationEdge]], common: set[str], limit: int) -> tuple[Edges, ...]:
    """Order by the weakest member's best support, with stable ties."""
    scores = []
    for edges in groups:
        best: dict[str, float] = {}
        for e in edges:
            best[e.dst_id] = max(e.weight, best.get(e.dst_id, 0.0))
        scores.append(best)
    ranked = sorted(common, key=lambda s: (-min(best[s] for best in scores), s))[:limit]
    order = {s: i for i, s in enumerate(ranked)}
    return tuple(
        tuple(
            sorted(
                (e for e in edges if e.dst_id in order),
                key=lambda e: (order[e.dst_id], -e.weight, e.verb),
            )
        )
        for edges in groups
    )
